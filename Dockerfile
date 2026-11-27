FROM python:3.12-slim

WORKDIR /app

# Install pure-Python bot dependencies (NO MetaTrader5 terminal inside bot container)
COPY requirements-bot.txt .
RUN pip install --no-cache-dir -r requirements-bot.txt

COPY config.yaml .
COPY main.py .
COPY smc_bot/ ./smc_bot/

RUN mkdir -p /app/output/cache

ENV PYTHONUNBUFFERED=1

# Run bot connected to the open-source Wine+MT5 HTTP Bridge container
CMD ["python", "main.py", "run", "--mode", "remote", "--confirm-live"]
