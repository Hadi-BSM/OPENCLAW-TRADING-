import os

# telegram setup - get token from @BotFather, chat id from @getmyid_bot
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "")

# set this to True if you just want alerts, False to also track simulated positions
ADVISOR_ONLY = True

# cfd settings
LEVERAGE = 5
ACCOUNT_BALANCE = 10000.0  # change to ur actual balance
RISK_PER_TRADE_PCT = 2.0
MAX_LOSS_PER_DAY_PCT = 6.0
SPREAD_COST_ESTIMATE = 0.0005
CFD_POINT_VALUE = 1.0  # usually 1.0 for stock cfds, check ur broker for indices

# scanning
SCAN_INTERVAL_SECONDS = 45
MAX_WORKERS = 12
COOLDOWN_SECONDS = 600  # dont alert same ticker within 10 min

# caching - so we dont hammer yahoo finance
OHLC_CACHE_SECONDS = 45
QUOTE_CACHE_SECONDS = 10
QUOTE_STALE_SECONDS = 120  # skip ticker if quote older than this
QUOTE_MAX_RETRIES = 2

# thresholds
BASE_THRESHOLD = 0.55
HIGH_CONVICTION = 0.80
MIN_SCORE_ACCEL = 0.03
THRESHOLD_ADJUSTMENTS = {
    "strong_bull": -0.10,
    "bull": -0.05,
    "neutral": 0.0,
    "bear": -0.05,
    "strong_bear": -0.10,
}

# position stuff (only matters if ADVISOR_ONLY is False)
MAX_POSITIONS = 5
MAX_HOLD_SECONDS = 4 * 3600  # 4 hours
TRAIL_ATR_MULTIPLIER = 1.5
MAX_SPREAD_MULTIPLIER = 2.5
PARTIAL_CLOSE_PCT = 0.50
MAX_PARTIALS = 2

# timeframes weighted for short term cfd trading
# 5m and 15m are primary, 1m is noise, 1d is just for context
TIMEFRAMES = {
    "1m":  {"period": "1d",   "weight": 0.10},
    "5m":  {"period": "5d",   "weight": 0.30},
    "15m": {"period": "10d",  "weight": 0.30},
    "1h":  {"period": "30d",  "weight": 0.20},
    "1d":  {"period": "6mo",  "weight": 0.10},
}

# indicator params
EMA_FAST = 9
EMA_SLOW = 21
EMA_TREND = 50
EMA_200 = 200
RSI_PERIOD = 14
RSI_OVERSOLD = 30
RSI_OVERBOUGHT = 70
MACD_FAST = 12
MACD_SLOW = 26
MACD_SIGNAL = 9
BB_PERIOD = 20
BB_STD = 2.0
ATR_PERIOD = 14
VOLUME_AVG_PERIOD = 20
ADX_PERIOD = 14
ADX_TRENDING = 20
STOCH_K = 14
STOCH_D = 3
FIB_LEVELS = [0.236, 0.382, 0.5, 0.618, 0.786]
DIVERGENCE_LOOKBACK = 14
DIVERGENCE_MIN_BARS = 5

# news
NEWS_ENABLED = True
NEWS_WEIGHT = 0.15
NEWS_CACHE_SECONDS = 300
NEWS_FETCH_TIMEOUT = 5  # hard cap so slow news doesnt block scans

# after hours - pre market 4am, market 9:30, close 4pm, after hours til 8pm (all ET)
AFTER_HOURS_ENABLED = True
AFTER_HOURS_SPREAD_PENALTY = 0.85
PREMARKET_START = 4
MARKET_OPEN = 9.5
MARKET_CLOSE = 16
AFTERHOURS_END = 20

# state persistence
STATE_SAVE_EVERY_N_CYCLES = 5
STATE_FILE = "state.json"
TRADES_LOG_FILE = "trades_log.json"

# tickers to scan - mostly high liquidity stuff that works well for cfds
UNIVERSE = [
    # mega caps
    "AAPL", "MSFT", "AMZN", "NVDA", "META", "GOOGL", "TSLA",
    "AVGO", "NFLX", "AMD", "ADBE", "CRM",
    # blue chips
    "JPM", "V", "UNH", "XOM", "JNJ", "PG", "MA", "HD",
    "CVX", "MRK", "LLY", "ABBV", "BAC", "KO", "WMT", "PFE",
    # high beta stuff (bigger moves)
    "COIN", "MARA", "RIOT", "SQ", "SHOP", "SNAP", "PLTR",
    "SOFI", "AFRM", "UPST", "RBLX", "ROKU", "DKNG", "HOOD",
    "ARM", "SMCI", "MSTR", "IONQ", "RGTI", "QBTS",
    # tech mid caps
    "CRWD", "PANW", "SNOW", "DDOG", "NET", "ZS", "MDB",
    "ABNB", "DASH", "UBER", "LYFT", "RIVN", "LCID",
    # energy
    "OXY", "SLB", "FANG", "DVN", "MPC",
    # other movers
    "COST", "TXN", "QCOM", "INTC", "MU", "AMAT",
    "PYPL", "INTU", "ISRG", "AMGN", "GILD",
    "BA", "CAT", "GE", "RTX", "LMT",
    "DIS", "CMCSA", "TMUS",
    "GS", "MS", "SCHW", "BLK", "AXP",
]

REGIME_TICKERS = ["SPY", "QQQ", "DIA"]
VIX_TICKER = "^VIX"
