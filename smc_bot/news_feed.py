"""100% open-source live news, economic calendar, and Gold (XAUUSD) macro sentiment engine."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
import json
import logging
from pathlib import Path
from typing import Optional
from urllib.request import Request, urlopen
import xml.etree.ElementTree as ET
from zoneinfo import ZoneInfo

from smc_bot.config import NewsConfig
from smc_bot.models import Bias

logger = logging.getLogger("smc_bot.news")

_USER_AGENT = "Mozilla/5.0 (compatible; OpenSourceSMCBot/1.0)"

# Gold-specific macro sentiment keywords (positive = bullish XAUUSD, negative = bearish XAUUSD)
_BULLISH_GOLD_KEYWORDS: dict[str, float] = {
    "rate cut": 1.5,
    "rate cuts": 1.5,
    "dovish": 1.4,
    "safe haven": 1.3,
    "safe-haven": 1.3,
    "geopolitical": 1.0,
    "escalat": 1.1,
    "conflict": 0.9,
    "war": 1.0,
    "recession": 1.2,
    "slowdown": 0.9,
    "dollar falls": 1.4,
    "dollar weakens": 1.4,
    "usd weakens": 1.4,
    "usd falls": 1.4,
    "gold rallies": 1.3,
    "gold surges": 1.4,
    "gold rises": 1.1,
    "gold jumps": 1.3,
    "central bank buying": 1.4,
    "etf inflows": 1.2,
    "yields fall": 1.2,
    "inflation cools": 0.8,
}

_BEARISH_GOLD_KEYWORDS: dict[str, float] = {
    "rate hike": 1.5,
    "rate hikes": 1.5,
    "hawkish": 1.4,
    "dollar surges": 1.4,
    "dollar strengthens": 1.4,
    "usd strengthens": 1.4,
    "usd rallies": 1.4,
    "yields jump": 1.3,
    "yields rise": 1.1,
    "yields surge": 1.3,
    "strong payrolls": 1.2,
    "nfp beats": 1.2,
    "ceasefire": 1.1,
    "gold drops": 1.3,
    "gold falls": 1.2,
    "gold slides": 1.2,
    "gold tumbles": 1.4,
    "profit taking": 0.8,
    "etf outflows": 1.2,
}


@dataclass(slots=True)
class EconomicEvent:
    title: str
    country: str
    time_utc: datetime
    impact: str  # "High" (Red), "Medium" (Orange), "Low" (Yellow)
    forecast: str = ""
    previous: str = ""
    actual: str = ""


@dataclass(slots=True)
class NewsArticle:
    title: str
    source: str
    published_utc: datetime
    link: str = ""
    sentiment_score: float = 0.0  # [-1.0, +1.0]


@dataclass(slots=True)
class NewsContext:
    as_of_utc: datetime
    in_blackout: bool = False
    blackout_reason: str = ""
    active_or_upcoming_events: list[EconomicEvent] = field(default_factory=list)
    upcoming_alerts: list[EconomicEvent] = field(default_factory=list)
    weekly_high_impact_events: list[EconomicEvent] = field(default_factory=list)
    recent_articles: list[NewsArticle] = field(default_factory=list)
    sentiment_score: float = 0.0
    sentiment_bias: Bias = Bias.NEUTRAL


def score_gold_headline(text: str) -> float:
    """Score a headline/summary for XAUUSD bullish (+) vs bearish (-) macro bias in [-1, 1]."""
    lowered = text.lower()
    raw = 0.0
    for kw, weight in _BULLISH_GOLD_KEYWORDS.items():
        if kw in lowered:
            raw += weight
    for kw, weight in _BEARISH_GOLD_KEYWORDS.items():
        if kw in lowered:
            raw -= weight
    if raw == 0.0:
        return 0.0
    # Smoothly clamp into [-1.0, +1.0]
    return round(max(-1.0, min(1.0, raw / 3.0)), 3)


def parse_calendar_json(raw_json: str) -> list[EconomicEvent]:
    """Parse public weekly economic calendar JSON (ForexFactory / Faireconomy format)."""
    data = json.loads(raw_json)
    events: list[EconomicEvent] = []
    for item in data:
        date_str = str(item.get("date", "")).strip()
        if not date_str:
            continue
        try:
            dt = datetime.fromisoformat(date_str)
            if dt.tzinfo is not None:
                dt_utc = dt.astimezone(timezone.utc).replace(tzinfo=None)
            else:
                dt_utc = dt
        except ValueError:
            continue

        events.append(
            EconomicEvent(
                title=str(item.get("title", "")).strip(),
                country=str(item.get("country", "")).strip().upper(),
                time_utc=dt_utc,
                impact=str(item.get("impact", "")).strip().title(),
                forecast=str(item.get("forecast", "")).strip(),
                previous=str(item.get("previous", "")).strip(),
                actual=str(item.get("actual", "")).strip(),
            )
        )
    events.sort(key=lambda e: e.time_utc)
    return events


def parse_rss_feed(xml_text: str, source_name: str, max_items: int = 15) -> list[NewsArticle]:
    """Parse standard RSS 2.0 or Atom XML feeds without external dependencies."""
    root = ET.fromstring(xml_text)
    articles: list[NewsArticle] = []

    # RSS 2.0 (<channel><item>...)
    items = root.findall(".//item")
    if items:
        for item in items[:max_items]:
            title = (item.findtext("title") or "").strip()
            if not title:
                continue
            desc = (item.findtext("description") or "").strip()
            link = (item.findtext("link") or "").strip()
            pub_raw = (item.findtext("pubDate") or "").strip()
            pub_dt = _parse_rss_datetime(pub_raw)
            articles.append(
                NewsArticle(
                    title=title,
                    source=source_name,
                    published_utc=pub_dt,
                    link=link,
                    sentiment_score=score_gold_headline(f"{title} {desc}"),
                )
            )
        return articles

    # Atom (<entry>...)
    ns = {"atom": "http://www.w3.org/2005/Atom"}
    entries = root.findall(".//atom:entry", ns) or root.findall(".//entry")
    for entry in entries[:max_items]:
        title = (
            entry.findtext("atom:title", default="", namespaces=ns)
            or entry.findtext("title")
            or ""
        ).strip()
        if not title:
            continue
        summary = (
            entry.findtext("atom:summary", default="", namespaces=ns)
            or entry.findtext("summary")
            or ""
        ).strip()
        updated = (
            entry.findtext("atom:updated", default="", namespaces=ns)
            or entry.findtext("updated")
            or ""
        ).strip()
        link_el = entry.find("atom:link", ns) or entry.find("link")
        link = link_el.attrib.get("href", "") if link_el is not None else ""
        articles.append(
            NewsArticle(
                title=title,
                source=source_name,
                published_utc=_parse_rss_datetime(updated),
                link=link,
                sentiment_score=score_gold_headline(f"{title} {summary}"),
            )
        )
    return articles


def _parse_rss_datetime(value: str) -> datetime:
    if not value:
        return datetime.now(timezone.utc).replace(tzinfo=None)
    try:
        dt = parsedate_to_datetime(value)
        if dt.tzinfo is not None:
            return dt.astimezone(timezone.utc).replace(tzinfo=None)
        return dt
    except Exception:
        pass
    try:
        dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
        if dt.tzinfo is not None:
            return dt.astimezone(timezone.utc).replace(tzinfo=None)
        return dt
    except Exception:
        return datetime.now(timezone.utc).replace(tzinfo=None)


def _is_high_impact_event(ev: EconomicEvent, cfg: NewsConfig) -> bool:
    currencies = {c.upper() for c in cfg.currencies}
    if ev.country not in currencies:
        return False
    impact = ev.impact.lower()
    if impact == "high":
        return True
    if cfg.include_fed_speeches and impact in ("high", "medium"):
        t = ev.title.lower()
        if any(kw in t for kw in ("fed ", "fomc", "powell", "federal reserve", "interest rate")):
            return True
    return False


def evaluate_news_context(
    now_utc: datetime,
    events: list[EconomicEvent],
    articles: list[NewsArticle],
    cfg: NewsConfig,
) -> NewsContext:
    """Compute ForexFactory Red-Folder USD blackout, upcoming alerts, and Gold news sentiment."""
    if now_utc.tzinfo is not None:
        now_cmp = now_utc.astimezone(timezone.utc).replace(tzinfo=None)
    else:
        now_cmp = now_utc

    relevant_events: list[EconomicEvent] = []
    upcoming_alerts: list[EconomicEvent] = []
    weekly_high: list[EconomicEvent] = []
    in_blackout = False
    blackout_reason = ""

    before_delta = timedelta(minutes=cfg.blackout_before_minutes)
    after_delta = timedelta(minutes=cfg.blackout_after_minutes)
    alert_seconds = cfg.alert_before_minutes * 60

    for ev in events:
        if not _is_high_impact_event(ev, cfg):
            continue
        weekly_high.append(ev)

        delta_sec = (ev.time_utc - now_cmp).total_seconds()
        # Keep events from last 12h through next 48h for active visibility
        if -12 * 3600 <= delta_sec <= 48 * 3600:
            relevant_events.append(ev)
        if 0 <= delta_sec <= alert_seconds:
            upcoming_alerts.append(ev)

        win_start = ev.time_utc - before_delta
        win_end = ev.time_utc + after_delta
        if cfg.block_high_impact_news and win_start <= now_cmp <= win_end and not in_blackout:
            in_blackout = True
            mins_diff = int(round(delta_sec / 60.0))
            timing = f"in {mins_diff}m" if mins_diff >= 0 else f"{abs(mins_diff)}m ago"
            blackout_reason = f"ForexFactory RED {ev.country} blackout: '{ev.title}' ({timing})"

    # Filter recent articles (last 12 hours) and compute weighted sentiment
    cutoff = now_cmp - timedelta(hours=12)
    recent = [a for a in articles if a.published_utc >= cutoff]
    if not recent:
        recent = articles[:10]

    scored = [a.sentiment_score for a in recent if a.sentiment_score != 0.0]
    avg_sentiment = round(sum(scored) / len(scored), 3) if scored else 0.0

    if avg_sentiment >= cfg.sentiment_threshold:
        sent_bias = Bias.BULLISH
    elif avg_sentiment <= -cfg.sentiment_threshold:
        sent_bias = Bias.BEARISH
    else:
        sent_bias = Bias.NEUTRAL

    return NewsContext(
        as_of_utc=now_cmp,
        in_blackout=in_blackout,
        blackout_reason=blackout_reason,
        active_or_upcoming_events=relevant_events,
        upcoming_alerts=upcoming_alerts,
        weekly_high_impact_events=weekly_high,
        recent_articles=recent[:15],
        sentiment_score=avg_sentiment,
        sentiment_bias=sent_bias,
    )


class OpenSourceNewsProvider:
    """Fetches and caches public economic calendar JSON + RSS news feeds with graceful fallback."""

    def __init__(self, cfg: NewsConfig) -> None:
        self.cfg = cfg
        self._last_fetch_utc: Optional[datetime] = None
        self._cached_events: list[EconomicEvent] = []
        self._cached_articles: list[NewsArticle] = []

    def _http_get(self, url: str, timeout: int = 8) -> str:
        req = Request(url, headers={"User-Agent": _USER_AGENT})
        with urlopen(req, timeout=timeout) as resp:
            return resp.read().decode("utf-8", errors="replace")

    def refresh(self, force: bool = False) -> tuple[list[EconomicEvent], list[NewsArticle]]:
        now = datetime.now(timezone.utc).replace(tzinfo=None)
        if (
            not force
            and self._last_fetch_utc is not None
            and (now - self._last_fetch_utc).total_seconds() < self.cfg.cache_ttl_seconds
        ):
            return self._cached_events, self._cached_articles

        events: list[EconomicEvent] = []
        if self.cfg.calendar_json_url:
            try:
                raw_cal = self._http_get(self.cfg.calendar_json_url)
                events = parse_calendar_json(raw_cal)
                self._save_cache("calendar_cache.json", raw_cal)
            except Exception as exc:
                logger.warning("Failed to fetch economic calendar (%s); trying local cache", exc)
                cached = self._load_cache("calendar_cache.json")
                if cached:
                    events = parse_calendar_json(cached)

        articles: list[NewsArticle] = []
        for feed in self.cfg.rss_feeds:
            try:
                xml_text = self._http_get(feed.url)
                articles.extend(parse_rss_feed(xml_text, source_name=feed.name))
            except Exception as exc:
                logger.debug("Failed to fetch RSS feed %s: %s", feed.name, exc)

        articles.sort(key=lambda a: a.published_utc, reverse=True)
        self._cached_events = events
        self._cached_articles = articles
        self._last_fetch_utc = now
        return events, articles

    def get_context(self, now_utc: Optional[datetime] = None, force_refresh: bool = False) -> NewsContext:
        if not self.cfg.enabled:
            return NewsContext(as_of_utc=now_utc or datetime.now(timezone.utc).replace(tzinfo=None))

        events, articles = self.refresh(force=force_refresh)
        ref_time = now_utc or datetime.now(timezone.utc).replace(tzinfo=None)
        return evaluate_news_context(ref_time, events, articles, self.cfg)

    def _save_cache(self, filename: str, content: str) -> None:
        if not self.cfg.cache_dir:
            return
        try:
            cache_path = Path(self.cfg.cache_dir) / filename
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_path.write_text(content, encoding="utf-8")
        except Exception:
            pass

    def _load_cache(self, filename: str) -> Optional[str]:
        if not self.cfg.cache_dir:
            return None
        cache_path = Path(self.cfg.cache_dir) / filename
        if cache_path.exists():
            return cache_path.read_text(encoding="utf-8")
        return None


def _fmt_ny(dt_utc: datetime) -> str:
    return dt_utc.replace(tzinfo=timezone.utc).astimezone(ZoneInfo("America/New_York")).strftime("%m-%d %H:%M NY")


def format_news_context(ctx: NewsContext) -> str:
    """Format NewsContext into a readable CLI/log summary."""
    lines = [
        f"News As Of (UTC) : {ctx.as_of_utc.strftime('%Y-%m-%d %H:%M')} ({_fmt_ny(ctx.as_of_utc)})",
        f"Blackout Active  : {ctx.in_blackout}" + (f" ({ctx.blackout_reason})" if ctx.in_blackout else ""),
        f"Gold Sentiment   : {ctx.sentiment_bias.value} (score={ctx.sentiment_score:+.3f})",
        f"Upcoming/Active  : {len(ctx.active_or_upcoming_events)} | This Week RED/Fed Evts: {len(ctx.weekly_high_impact_events)}",
    ]
    display_events = ctx.active_or_upcoming_events or ctx.weekly_high_impact_events
    for ev in display_events[:8]:
        tag = "RED" if ev.impact.lower() == "high" else ev.impact.upper()
        lines.append(
            f"  - [{ev.country} {tag}] {_fmt_ny(ev.time_utc)} | "
            f"{ev.title} (act={ev.actual or '-'}, fcst={ev.forecast or '-'}, prev={ev.previous or '-'})"
        )
    lines.append(f"Recent Headlines : {len(ctx.recent_articles)}")
    for art in ctx.recent_articles[:6]:
        lines.append(
            f"  - [{art.source} | {art.sentiment_score:+.2f}] {art.title}"
        )
    return "\n".join(lines)
