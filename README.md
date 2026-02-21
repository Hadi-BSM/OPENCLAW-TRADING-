# OpenClaw

A trading agent that scans ~90 tickers across multiple timeframes, runs technical analysis + news sentiment, and sends you buy/short alerts on Telegram in plain English. Built for CFD trading with 5x leverage.

You text it a ticker like `NVDA` and it tells you whether to buy or short, where to enter, where to put your stop, and why — without making you read a chart.

## How it works

The scanner runs every 45 seconds during market hours (including pre-market and after-hours). For each ticker it:

1. Pulls OHLCV data across 5 timeframes (1m, 5m, 15m, 1h, 1d)
2. Computes 14 indicator groups per timeframe (EMAs, RSI, MACD, Bollinger Bands, Stochastic, ADX, VWAP, OBV, Fibonacci retracements, swing structure, divergences, candlestick patterns, momentum, volume)
3. Scores long vs short independently, weights across timeframes
4. Adjusts for market regime (SPY/QQQ/VIX analysis) and news sentiment
5. If the score passes the threshold, sends you a Telegram alert

## Setup

```bash
pip install -r requirements.txt
```

You need a Telegram bot:
1. Message @BotFather on Telegram → `/newbot` → copy the token
2. Message @getmyid_bot → copy your chat ID
3. Set them as environment variables:
```bash
export TELEGRAM_BOT_TOKEN="your_token"
export TELEGRAM_CHAT_ID="your_id"
```
Or just edit `config.py` directly.

Then run:
```bash
python3 main.py
```

## What the alerts look like

```
🟢 NVDA — BUY (really strong signal)

💰 Here's the play:
• Buy around $142.50
• Set stop loss at $139.80 (you lose $200 if wrong)
• Take profit at $147.20 (you make ~$470)

📊 Risk/Reward: 2.35:1

📝 Why this trade:
  • Momentum is picking up speed
  • Price pulled back to the sweet spot for entries
  • Smart money is buying in
  • Big volume — real money is moving

✅ VERDICT: Good trade. Risk/reward is solid.
```

## Telegram commands

- `/check AAPL` — full analysis of a ticker
- `/regime` — overall market mood (bullish/bearish/neutral)
- `/news TSLA` — recent headlines + sentiment score
- `/positions` — open positions (if sim-tracking is on)
- `/pnl` — trade history and stats

Or just text it naturally: `is AAPL a buy?`, `should I short TSLA?`, `NVDA`

## Project structure

```
config.py        - all settings (leverage, thresholds, tickers, etc)
engine.py        - technical analysis and scoring
news.py          - scrapes yahoo finance + finviz, sentiment analysis
positions.py     - position management with tiered exits (optional)
telegram_bot.py  - bot interface, plain english formatting
main.py          - scanner loop + entry point
```

## Important notes

**Data source:** Uses yfinance which has ~15min delay on free tier. For real trading you need to replace `get_live_quote()` in `main.py` with your broker's API. The function just returns `(bid, ask)`.

**Advisor mode:** By default `ADVISOR_ONLY = True` — the bot only sends alerts. It doesn't track positions or simulate trades. Set to `False` in config if you want that.

**Thread safety:** The scanner runs in a background thread while the Telegram bot runs in the main async loop. All shared state (positions, P&L) is protected with locks.

**State persistence:** Cooldowns and previous scores are saved to disk so restarting doesn't spam duplicate alerts.

## Disclaimer

This is a side project. Not financial advice. CFD trading with leverage can lose you more than your deposit. Paper trade first.
