#property copyright "SMC XAUUSD Open-Source Bot"
#property version   "1.00"
#property strict

#include <Trade\Trade.mqh>

input string DefaultSym = "XAUUSD";
input int    PollMs     = 200;

CTrade   g_trade;
string   g_symbol = "XAUUSD";
datetime g_last_m5_time = 0;
bool     g_initial_rates_sent = false;
int      g_tick_counter = 0;

string FormatIsoUtc(datetime t)
{
   MqlDateTime dt;
   TimeToStruct(t, dt);
   return StringFormat("%04d-%02d-%02dT%02d:%02d:%02d", dt.year, dt.mon, dt.day, dt.hour, dt.min, dt.sec);
}

string JsonEscape(string s)
{
   StringReplace(s, "\\", "\\\\");
   StringReplace(s, "\"", "\\\"");
   return s;
}

ENUM_TIMEFRAMES ParseTf(string tf)
{
   if(tf == "M1")  return PERIOD_M1;
   if(tf == "M5")  return PERIOD_M5;
   if(tf == "M15") return PERIOD_M15;
   if(tf == "M30") return PERIOD_M30;
   if(tf == "H1")  return PERIOD_H1;
   if(tf == "H4")  return PERIOD_H4;
   if(tf == "D1")  return PERIOD_D1;
   return PERIOD_M5;
}

bool WriteTextFileAtomic(string filename, string content)
{
   string tmp = filename + ".tmp";
   int fh = FileOpen(tmp, FILE_WRITE | FILE_TXT | FILE_ANSI);
   if(fh == INVALID_HANDLE) return false;
   FileWriteString(fh, content);
   FileClose(fh);
   return FileMove(tmp, 0, filename, FILE_REWRITE);
}

string ResolveActiveGoldSymbol(string preferred)
{
   string candidates[6];
   candidates[0] = preferred;
   candidates[1] = "XAUUSD";
   candidates[2] = "GOLD";
   candidates[3] = "XAUUSDm";
   candidates[4] = "GOLDmicro";
   candidates[5] = "XAUUSD.a";
   for(int i = 0; i < 6; i++)
   {
      string s = candidates[i];
      if(StringLen(s) > 0 && SymbolSelect(s, true) && SymbolInfoDouble(s, SYMBOL_BID) > 0)
         return s;
   }
   SymbolSelect(preferred, true);
   return preferred;
}

string LoadTargetSymbol()
{
   string sym = DefaultSym;
   int fh = FileOpen("smc_bridge_symbol.txt", FILE_READ | FILE_TXT | FILE_ANSI);
   if(fh != INVALID_HANDLE)
   {
      string line = FileReadString(fh);
      StringTrimLeft(line);
      StringTrimRight(line);
      if(StringLen(line) > 0) sym = line;
      FileClose(fh);
   }
   return ResolveActiveGoldSymbol(sym);
}

bool PushRates(string sym, string tf_str, int count)
{
   ENUM_TIMEFRAMES tf = ParseTf(tf_str);
   MqlRates rates[];
   ArraySetAsSeries(rates, false);
   int copied = CopyRates(sym, tf, 0, count, rates);
   if(copied <= 0)
   {
      if(g_tick_counter % 25 == 0)
         PrintFormat("SMCBridgeEA CopyRates(%s, %s, %d) returned %d err=%d", sym, tf_str, count, copied, GetLastError());
      return false;
   }

   string json = "{\"symbol\":\"" + JsonEscape(sym) + "\",\"timeframe\":\"" + tf_str + "\",\"rates\":[";
   for(int i = 0; i < copied; i++)
   {
      if(i > 0) json += ",";
      json += StringFormat(
         "{\"time\":\"%s\",\"open\":%.5f,\"high\":%.5f,\"low\":%.5f,\"close\":%.5f,\"tick_volume\":%I64d}",
         FormatIsoUtc(rates[i].time),
         rates[i].open,
         rates[i].high,
         rates[i].low,
         rates[i].close,
         rates[i].tick_volume
      );
   }
   json += "]}";
   return WriteTextFileAtomic("smc_rates_" + tf_str + ".json", json);
}

void PushAllTimeframes()
{
   PushRates(g_symbol, "H1", 250);
   PushRates(g_symbol, "M15", 300);
   PushRates(g_symbol, "M5", 300);
   PushRates(g_symbol, "M1", 150);
}

string BuildHeartbeatJson()
{
   double bid = SymbolInfoDouble(g_symbol, SYMBOL_BID);
   double ask = SymbolInfoDouble(g_symbol, SYMBOL_ASK);
   datetime srv_t = TimeCurrent();
   if(srv_t <= 0) srv_t = TimeTradeServer();
   double equity = AccountInfoDouble(ACCOUNT_EQUITY);

   int digits = (int)SymbolInfoInteger(g_symbol, SYMBOL_DIGITS);
   double point = SymbolInfoDouble(g_symbol, SYMBOL_POINT);
   double tick_size = SymbolInfoDouble(g_symbol, SYMBOL_TRADE_TICK_SIZE);
   double tick_value = SymbolInfoDouble(g_symbol, SYMBOL_TRADE_TICK_VALUE);
   double contract_size = SymbolInfoDouble(g_symbol, SYMBOL_TRADE_CONTRACT_SIZE);
   double vol_min = SymbolInfoDouble(g_symbol, SYMBOL_VOLUME_MIN);
   double vol_max = SymbolInfoDouble(g_symbol, SYMBOL_VOLUME_MAX);
   double vol_step = SymbolInfoDouble(g_symbol, SYMBOL_VOLUME_STEP);
   int stops_level = (int)SymbolInfoInteger(g_symbol, SYMBOL_TRADE_STOPS_LEVEL);
   int spread = (int)SymbolInfoInteger(g_symbol, SYMBOL_SPREAD);

   string pos_json = "[";
   bool first_pos = true;
   int total = PositionsTotal();
   for(int i = 0; i < total; i++)
   {
      ulong ticket = PositionGetTicket(i);
      if(ticket == 0) continue;
      if(PositionGetString(POSITION_SYMBOL) != g_symbol) continue;
      if(!first_pos) pos_json += ",";
      first_pos = false;

      string side = (PositionGetInteger(POSITION_TYPE) == POSITION_TYPE_BUY) ? "BUY" : "SELL";
      pos_json += StringFormat(
         "{\"ticket\":%I64u,\"symbol\":\"%s\",\"side\":\"%s\",\"volume\":%.4f,\"open_price\":%.5f,"
         "\"open_time\":\"%s\",\"stop_loss\":%.5f,\"take_profit\":%.5f,\"initial_sl\":%.5f,"
         "\"comment\":\"%s\",\"magic\":%I64d,\"profit\":%.2f}",
         ticket,
         JsonEscape(g_symbol),
         side,
         PositionGetDouble(POSITION_VOLUME),
         PositionGetDouble(POSITION_PRICE_OPEN),
         FormatIsoUtc((datetime)PositionGetInteger(POSITION_TIME)),
         PositionGetDouble(POSITION_SL),
         PositionGetDouble(POSITION_TP),
         PositionGetDouble(POSITION_SL),
         JsonEscape(PositionGetString(POSITION_COMMENT)),
         PositionGetInteger(POSITION_MAGIC),
         PositionGetDouble(POSITION_PROFIT)
      );
   }
   pos_json += "]";

   return StringFormat(
      "{\"symbol\":\"%s\",\"bid\":%.5f,\"ask\":%.5f,\"time\":\"%s\",\"equity\":%.2f,"
      "\"spec\":{\"name\":\"%s\",\"digits\":%d,\"point\":%.8f,\"tick_size\":%.8f,\"tick_value\":%.5f,"
      "\"contract_size\":%.2f,\"volume_min\":%.4f,\"volume_max\":%.4f,\"volume_step\":%.4f,"
      "\"stops_level\":%d,\"spread_points\":%d},\"positions\":%s}",
      JsonEscape(g_symbol), bid, ask, FormatIsoUtc(srv_t), equity,
      JsonEscape(g_symbol), digits, point, tick_size, tick_value,
      contract_size, vol_min, vol_max, vol_step,
      stops_level, spread, pos_json
   );
}

void HandleCommand(string line)
{
   StringTrimLeft(line);
   StringTrimRight(line);
   if(StringLen(line) == 0) return;

   string parts[];
   int n = StringSplit(line, '|', parts);
   if(n < 3 || parts[0] != "CMD") return;

   string cmd_id = parts[1];
   string action = parts[2];
   string res_file = "smc_res_" + cmd_id + ".json";

   if(action == "RATES" && n >= 6)
   {
      bool ok = PushRates(parts[3], parts[4], (int)StringToInteger(parts[5]));
      WriteTextFileAtomic(res_file, StringFormat("{\"id\":\"%s\",\"ok\":%s}", cmd_id, ok ? "true" : "false"));
   }
   else if(action == "ORDER" && n >= 10)
   {
      string sym = parts[3];
      string side = parts[4];
      double vol = StringToDouble(parts[5]);
      double sl = StringToDouble(parts[6]);
      double tp = StringToDouble(parts[7]);
      long magic = StringToInteger(parts[8]);
      string comment = parts[9];

      SymbolSelect(sym, true);
      g_trade.SetExpertMagicNumber((ulong)magic);
      g_trade.SetDeviationInPoints(30);
      int digits = (int)SymbolInfoInteger(sym, SYMBOL_DIGITS);
      sl = NormalizeDouble(sl, digits);
      tp = NormalizeDouble(tp, digits);

      bool ok = (side == "BUY") ? g_trade.Buy(vol, sym, 0.0, sl, tp, comment) : g_trade.Sell(vol, sym, 0.0, sl, tp, comment);
      ulong pos_ticket = g_trade.ResultOrder();
      double open_price = g_trade.ResultPrice();
      if(open_price <= 0) open_price = (side == "BUY") ? SymbolInfoDouble(sym, SYMBOL_ASK) : SymbolInfoDouble(sym, SYMBOL_BID);

      for(int i = PositionsTotal() - 1; i >= 0; i--)
      {
         ulong tk = PositionGetTicket(i);
         if(tk != 0 && PositionGetString(POSITION_SYMBOL) == sym && PositionGetInteger(POSITION_MAGIC) == magic)
         {
            pos_ticket = tk;
            open_price = PositionGetDouble(POSITION_PRICE_OPEN);
            break;
         }
      }

      string res_json = StringFormat(
         "{\"id\":\"%s\",\"ok\":%s,\"retcode\":%u,\"error\":\"%s\",\"ticket\":%I64u,\"symbol\":\"%s\","
         "\"side\":\"%s\",\"volume\":%.4f,\"open_price\":%.5f,\"open_time\":\"%s\",\"stop_loss\":%.5f,"
         "\"take_profit\":%.5f,\"initial_sl\":%.5f,\"comment\":\"%s\",\"magic\":%I64d}",
         cmd_id, ok ? "true" : "false", g_trade.ResultRetcode(), JsonEscape(g_trade.ResultRetcodeDescription()),
         pos_ticket, JsonEscape(sym), side, vol, open_price, FormatIsoUtc(TimeCurrent()),
         sl, tp, sl, JsonEscape(comment), magic
      );
      WriteTextFileAtomic(res_file, res_json);
   }
   else if(action == "MODIFY" && n >= 6)
   {
      ulong ticket = (ulong)StringToInteger(parts[3]);
      double sl = StringToDouble(parts[4]);
      double tp = StringToDouble(parts[5]);
      bool ok = g_trade.PositionModify(ticket, sl, tp);
      WriteTextFileAtomic(res_file, StringFormat("{\"id\":\"%s\",\"ok\":%s}", cmd_id, ok ? "true" : "false"));
   }
   else if(action == "CLOSED" && n >= 4)
   {
      ulong pos_id = (ulong)StringToInteger(parts[3]);
      if(!HistorySelectByPosition(pos_id))
      {
         WriteTextFileAtomic(res_file, StringFormat("{\"id\":\"%s\",\"ok\":true,\"closed_trade\":null}", cmd_id));
         return;
      }
      int deals = HistoryDealsTotal();
      ulong out_deal = 0;
      for(int i = deals - 1; i >= 0; i--)
      {
         ulong dticket = HistoryDealGetTicket(i);
         long entry = HistoryDealGetInteger(dticket, DEAL_ENTRY);
         if(entry == DEAL_ENTRY_OUT || entry == DEAL_ENTRY_INOUT)
         {
            out_deal = dticket;
            break;
         }
      }
      if(out_deal == 0)
      {
         WriteTextFileAtomic(res_file, StringFormat("{\"id\":\"%s\",\"ok\":true,\"closed_trade\":null}", cmd_id));
         return;
      }
      double close_price = HistoryDealGetDouble(out_deal, DEAL_PRICE);
      double pnl = HistoryDealGetDouble(out_deal, DEAL_PROFIT) + HistoryDealGetDouble(out_deal, DEAL_SWAP) + HistoryDealGetDouble(out_deal, DEAL_COMMISSION);
      long reason = HistoryDealGetInteger(out_deal, DEAL_REASON);
      string exit_reason = "CLOSED";
      if(reason == DEAL_REASON_TP) exit_reason = "TP";
      else if(reason == DEAL_REASON_SL) exit_reason = "SL";
      datetime close_t = (datetime)HistoryDealGetInteger(out_deal, DEAL_TIME);

      string res_json = StringFormat(
         "{\"id\":\"%s\",\"ok\":true,\"closed_trade\":{\"close_price\":%.5f,\"pnl\":%.2f,\"exit_reason\":\"%s\",\"close_time\":\"%s\"}}",
         cmd_id, close_price, pnl, exit_reason, FormatIsoUtc(close_t)
      );
      WriteTextFileAtomic(res_file, res_json);
   }
}

void PollFileCommands()
{
   if(!FileIsExist("smc_cmd.txt")) return;
   int fh = FileOpen("smc_cmd.txt", FILE_READ | FILE_TXT | FILE_ANSI);
   if(fh == INVALID_HANDLE) return;
   string all_cmds = "";
   while(!FileIsEnding(fh))
   {
      all_cmds += FileReadString(fh) + "\n";
   }
   FileClose(fh);
   FileDelete("smc_cmd.txt");

   string lines[];
   int count = StringSplit(all_cmds, '\n', lines);
   for(int i = 0; i < count; i++)
      HandleCommand(lines[i]);
}

int OnInit()
{
   g_symbol = LoadTargetSymbol();
   PrintFormat("SMCBridgeEA initialized (File IPC) for symbol=%s", g_symbol);
   EventSetMillisecondTimer(PollMs);
   return(INIT_SUCCEEDED);
}

void OnDeinit(const int reason)
{
   EventKillTimer();
}

void OnTimer()
{
   g_tick_counter++;
   if(SymbolInfoDouble(g_symbol, SYMBOL_BID) <= 0 && g_tick_counter % 10 == 0)
      g_symbol = ResolveActiveGoldSymbol(g_symbol);

   WriteTextFileAtomic("smc_heartbeat.json", BuildHeartbeatJson());

   datetime cur_m5 = iTime(g_symbol, PERIOD_M5, 0);
   if(!g_initial_rates_sent || (cur_m5 > 0 && cur_m5 != g_last_m5_time))
   {
      if(SymbolInfoDouble(g_symbol, SYMBOL_BID) > 0)
      {
         PushAllTimeframes();
         g_last_m5_time = cur_m5;
         g_initial_rates_sent = true;
      }
   }

   PollFileCommands();
}
