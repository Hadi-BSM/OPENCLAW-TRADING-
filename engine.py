"""
multi-timeframe technical analysis engine.
fetches ohlcv data, computes indicators, scores setups, generates signals.
the scoring is weighted across 5 timeframes and 14 different indicator groups.
"""

import logging
import time
import numpy as np
import pandas as pd
import yfinance as yf
from ta.trend import EMAIndicator, MACD, ADXIndicator
from ta.momentum import RSIIndicator, StochasticOscillator
from ta.volatility import BollingerBands, AverageTrueRange
from ta.volume import VolumeWeightedAveragePrice, OnBalanceVolumeIndicator
from scipy.signal import argrelextrema
from dataclasses import dataclass, field
from typing import Optional
import threading
import config as cfg

log = logging.getLogger("openclaw.engine")

# ohlc cache so we dont refetch the same data multiple times per cycle
_ohlc_cache = {}
_ohlc_lock = threading.Lock()


def fetch_data(ticker, interval, period):
    """fetch ohlcv with caching. reuses data within same scan cycle."""
    key = f"{ticker}_{interval}"
    now = time.time()

    with _ohlc_lock:
        if key in _ohlc_cache:
            cached_time, cached_df = _ohlc_cache[key]
            if now - cached_time < cfg.OHLC_CACHE_SECONDS:
                return cached_df

    try:
        df = yf.download(
            ticker, interval=interval, period=period,
            progress=False, auto_adjust=True, prepost=True,
        )
        if df.empty or len(df) < 50:
            return None
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df.dropna(inplace=True)

        with _ohlc_lock:
            _ohlc_cache[key] = (now, df)
        return df
    except Exception as e:
        log.warning(f"fetch failed {ticker} [{interval}]: {e}")
        return None


def clear_ohlc_cache():
    """clear old entries, called at start of each scan cycle"""
    now = time.time()
    with _ohlc_lock:
        stale = [k for k, (t, _) in _ohlc_cache.items()
                 if now - t > cfg.OHLC_CACHE_SECONDS * 2]
        for k in stale:
            del _ohlc_cache[k]


def fetch_regime_data():
    result = {}
    for t in cfg.REGIME_TICKERS + [cfg.VIX_TICKER]:
        df = fetch_data(t, "1h", "30d")
        if df is not None:
            result[t] = df
    return result


# ---- data structures ----

@dataclass
class Indicators:
    price: float = 0.0
    open: float = 0.0
    high: float = 0.0
    low: float = 0.0
    ema_fast: float = 0.0
    ema_slow: float = 0.0
    ema_trend: float = 0.0
    ema_200: float = 0.0
    rsi: float = 50.0
    rsi_prev: float = 50.0
    macd_line: float = 0.0
    macd_signal: float = 0.0
    macd_hist: float = 0.0
    macd_hist_prev: float = 0.0
    stoch_k: float = 50.0
    stoch_d: float = 50.0
    bb_upper: float = 0.0
    bb_middle: float = 0.0
    bb_lower: float = 0.0
    bb_pct: float = 0.5
    bb_width: float = 0.0
    atr: float = 0.0
    atr_pct: float = 0.0
    adx: float = 0.0
    plus_di: float = 0.0
    minus_di: float = 0.0
    vwap: float = 0.0
    obv_slope: float = 0.0
    volume_ratio: float = 1.0
    momentum_score: float = 0.0
    volatility_rank: float = 0.5

@dataclass
class FibLevels:
    trend: str = "none"  # "up" or "down"
    swing_high: float = 0.0
    swing_low: float = 0.0
    levels: dict = field(default_factory=dict)
    nearest_support: float = 0.0
    nearest_resistance: float = 0.0
    current_zone: str = "none"

@dataclass
class Divergence:
    bullish_rsi: bool = False
    bearish_rsi: bool = False
    bullish_macd: bool = False
    bearish_macd: bool = False
    hidden_bull: bool = False
    hidden_bear: bool = False

@dataclass
class MarketStructure:
    trend: str = "neutral"
    swing_highs: list = field(default_factory=list)
    swing_lows: list = field(default_factory=list)
    last_swing_high: float = 0.0
    last_swing_low: float = 0.0
    supports: list = field(default_factory=list)
    resistances: list = field(default_factory=list)
    nearest_support: float = 0.0
    nearest_resistance: float = 0.0

@dataclass
class Signal:
    ticker: str
    side: str  # "long" or "short"
    score: float
    entry: float = 0.0
    stop: float = 0.0
    target1: float = 0.0
    target2: float = 0.0
    risk_reward: float = 0.0
    risk_dollars: float = 0.0
    potential_profit: float = 0.0
    atr: float = 0.0
    regime: str = "neutral"
    session: str = "market"
    news_sentiment: float = 0.0
    reasons: list = field(default_factory=list)
    warnings: list = field(default_factory=list)
    timeframe_scores: dict = field(default_factory=dict)
    fib_context: str = ""
    key_levels: dict = field(default_factory=dict)

@dataclass
class ScanResult:
    ticker: str
    score: Optional[float]
    signal: Optional[Signal]
    error: Optional[str] = None
    latency_ms: float = 0.0


# ---- indicator computation ----

def compute_indicators(df):
    """compute all technical indicators from ohlcv dataframe"""
    try:
        close = df["Close"]
        high = df["High"]
        low = df["Low"]
        volume = df["Volume"]

        ind = Indicators()
        ind.price = float(close.iloc[-1])
        ind.open = float(df["Open"].iloc[-1])
        ind.high = float(high.iloc[-1])
        ind.low = float(low.iloc[-1])

        # emas
        ind.ema_fast = float(EMAIndicator(close, cfg.EMA_FAST).ema_indicator().iloc[-1])
        ind.ema_slow = float(EMAIndicator(close, cfg.EMA_SLOW).ema_indicator().iloc[-1])
        ind.ema_trend = float(EMAIndicator(close, cfg.EMA_TREND).ema_indicator().iloc[-1])
        if len(close) >= cfg.EMA_200:
            ind.ema_200 = float(EMAIndicator(close, cfg.EMA_200).ema_indicator().iloc[-1])
        else:
            ind.ema_200 = ind.ema_trend  # fallback if not enough data

        # rsi
        rsi_series = RSIIndicator(close, cfg.RSI_PERIOD).rsi()
        ind.rsi = float(rsi_series.iloc[-1])
        ind.rsi_prev = float(rsi_series.iloc[-2]) if len(rsi_series) > 1 else ind.rsi

        # macd
        macd = MACD(close, cfg.MACD_FAST, cfg.MACD_SLOW, cfg.MACD_SIGNAL)
        ind.macd_line = float(macd.macd().iloc[-1])
        ind.macd_signal = float(macd.macd_signal().iloc[-1])
        hist = macd.macd_diff()
        ind.macd_hist = float(hist.iloc[-1])
        ind.macd_hist_prev = float(hist.iloc[-2]) if len(hist) > 1 else 0

        # bollinger bands
        bb = BollingerBands(close, cfg.BB_PERIOD, cfg.BB_STD)
        ind.bb_upper = float(bb.bollinger_hband().iloc[-1])
        ind.bb_middle = float(bb.bollinger_mavg().iloc[-1])
        ind.bb_lower = float(bb.bollinger_lband().iloc[-1])
        ind.bb_pct = float(bb.bollinger_pband().iloc[-1])
        ind.bb_width = (ind.bb_upper - ind.bb_lower) / ind.bb_middle if ind.bb_middle > 0 else 0

        # atr + volatility percentile
        atr_obj = AverageTrueRange(high, low, close, cfg.ATR_PERIOD)
        atr_series = atr_obj.average_true_range()
        ind.atr = float(atr_series.iloc[-1])
        ind.atr_pct = ind.atr / ind.price if ind.price > 0 else 0
        if len(atr_series) >= 50:
            atr_vals = atr_series.iloc[-50:].values
            ind.volatility_rank = float(np.sum(atr_vals < ind.atr) / len(atr_vals))

        # adx + directional indicators
        adx = ADXIndicator(high, low, close, cfg.ADX_PERIOD)
        ind.adx = float(adx.adx().iloc[-1])
        ind.plus_di = float(adx.adx_pos().iloc[-1])
        ind.minus_di = float(adx.adx_neg().iloc[-1])

        # stochastic
        stoch = StochasticOscillator(high, low, close, cfg.STOCH_K, cfg.STOCH_D)
        ind.stoch_k = float(stoch.stoch().iloc[-1])
        ind.stoch_d = float(stoch.stoch_signal().iloc[-1])

        # vwap (can fail on some timeframes)
        try:
            vwap = VolumeWeightedAveragePrice(high, low, close, volume)
            ind.vwap = float(vwap.volume_weighted_average_price().iloc[-1])
        except Exception:
            ind.vwap = ind.price

        # obv slope - linear regression over last 10 bars
        obv = OnBalanceVolumeIndicator(close, volume).on_balance_volume()
        if len(obv) >= 10:
            obv_recent = obv.iloc[-10:].values
            x = np.arange(len(obv_recent))
            slope = np.polyfit(x, obv_recent, 1)[0]
            ind.obv_slope = slope / (abs(obv_recent.mean()) + 1e-10)

        # volume vs average
        vol_avg = volume.rolling(cfg.VOLUME_AVG_PERIOD).mean().iloc[-1]
        ind.volume_ratio = float(volume.iloc[-1] / vol_avg) if vol_avg > 0 else 1.0

        # momentum - rate of change over 5 and 10 bars
        if len(close) >= 11:
            roc_5 = (ind.price - float(close.iloc[-6])) / float(close.iloc[-6]) * 100
            roc_10 = (ind.price - float(close.iloc[-11])) / float(close.iloc[-11]) * 100
            ind.momentum_score = roc_5 * 0.6 + roc_10 * 0.4

        return ind
    except Exception as e:
        log.warning(f"indicator computation failed: {e}")
        return None


# ---- fibonacci retracements ----

def compute_fibonacci(df, price):
    """find recent swing high/low and compute fib levels"""
    fib = FibLevels()
    try:
        highs = df["High"].values
        lows = df["Low"].values
        order = min(10, len(highs) // 4)
        if order < 2:
            return fib

        sh_idx = argrelextrema(highs, np.greater, order=order)[0]
        sl_idx = argrelextrema(lows, np.less, order=order)[0]
        if len(sh_idx) == 0 or len(sl_idx) == 0:
            return fib

        recent_high = float(highs[sh_idx[-1]])
        recent_low = float(lows[sl_idx[-1]])

        # which came last determines trend direction
        if sh_idx[-1] > sl_idx[-1]:
            fib.trend = "up"
            diff = recent_high - recent_low
            for level in cfg.FIB_LEVELS:
                fib.levels[level] = round(recent_high - diff * level, 2)
        else:
            fib.trend = "down"
            diff = recent_high - recent_low
            for level in cfg.FIB_LEVELS:
                fib.levels[level] = round(recent_low + diff * level, 2)

        fib.swing_high = recent_high
        fib.swing_low = recent_low

        # nearest levels
        all_fib = sorted(fib.levels.values())
        supports = [l for l in all_fib if l < price]
        resistances = [l for l in all_fib if l > price]
        fib.nearest_support = supports[-1] if supports else fib.swing_low
        fib.nearest_resistance = resistances[0] if resistances else fib.swing_high

        # figure out which zone price is in
        if diff > 0:
            if fib.trend == "up":
                retrace = (recent_high - price) / diff
            else:
                retrace = (price - recent_low) / diff

            if retrace < 0:
                fib.current_zone = "extended"
            elif retrace <= 0.382:
                fib.current_zone = "premium"
            elif retrace <= 0.618:
                fib.current_zone = "golden_zone"  # the 38.2-61.8% sweet spot
            elif retrace <= 0.786:
                fib.current_zone = "discount"
            else:
                fib.current_zone = "danger"

        return fib
    except Exception:
        return fib


# ---- divergence detection ----
# regular bullish div: price lower low, rsi higher low (reversal signal)
# regular bearish div: price higher high, rsi lower high
# hidden versions are trend continuation signals

def detect_divergences(df, ind):
    div = Divergence()
    try:
        close = df["Close"].values
        rsi_vals = RSIIndicator(df["Close"], cfg.RSI_PERIOD).rsi().values
        macd_hist = MACD(df["Close"], cfg.MACD_FAST, cfg.MACD_SLOW, cfg.MACD_SIGNAL).macd_diff().values

        lb = cfg.DIVERGENCE_LOOKBACK
        if len(close) < lb + cfg.DIVERGENCE_MIN_BARS:
            return div

        recent_close = close[-lb:]
        recent_rsi = rsi_vals[-lb:]
        recent_macd = macd_hist[-lb:]
        order = max(2, lb // 5)

        low_idx = argrelextrema(recent_close, np.less, order=order)[0]
        high_idx = argrelextrema(recent_close, np.greater, order=order)[0]

        min_bars = cfg.DIVERGENCE_MIN_BARS

        # check lows for bullish divergences
        if len(low_idx) >= 2:
            i1, i2 = low_idx[-2], low_idx[-1]
            if i2 - i1 >= min_bars:
                if recent_close[i2] < recent_close[i1] and recent_rsi[i2] > recent_rsi[i1]:
                    div.bullish_rsi = True
                if recent_close[i2] > recent_close[i1] and recent_rsi[i2] < recent_rsi[i1]:
                    div.hidden_bull = True

        # check highs for bearish divergences
        if len(high_idx) >= 2:
            i1, i2 = high_idx[-2], high_idx[-1]
            if i2 - i1 >= min_bars:
                if recent_close[i2] > recent_close[i1] and recent_rsi[i2] < recent_rsi[i1]:
                    div.bearish_rsi = True
                if recent_close[i2] < recent_close[i1] and recent_rsi[i2] > recent_rsi[i1]:
                    div.hidden_bear = True

        # macd divergences too
        if len(low_idx) >= 2:
            i1, i2 = low_idx[-2], low_idx[-1]
            if i2 - i1 >= min_bars and recent_close[i2] < recent_close[i1] and recent_macd[i2] > recent_macd[i1]:
                div.bullish_macd = True
        if len(high_idx) >= 2:
            i1, i2 = high_idx[-2], high_idx[-1]
            if i2 - i1 >= min_bars and recent_close[i2] > recent_close[i1] and recent_macd[i2] < recent_macd[i1]:
                div.bearish_macd = True

        return div
    except Exception:
        return div


# ---- market structure (swing highs/lows, trend, s/r) ----

def detect_structure(df):
    ms = MarketStructure()
    try:
        highs = df["High"].values
        lows = df["Low"].values
        price = float(df["Close"].values[-1])
        order = min(5, len(highs) // 6)
        if order < 2:
            return ms

        sh_idx = argrelextrema(highs, np.greater, order=order)[0]
        sl_idx = argrelextrema(lows, np.less, order=order)[0]
        ms.swing_highs = [(int(i), float(highs[i])) for i in sh_idx[-5:]]
        ms.swing_lows = [(int(i), float(lows[i])) for i in sl_idx[-5:]]

        if ms.swing_highs:
            ms.last_swing_high = ms.swing_highs[-1][1]
        if ms.swing_lows:
            ms.last_swing_low = ms.swing_lows[-1][1]

        # trend from swing structure
        if len(ms.swing_highs) >= 2 and len(ms.swing_lows) >= 2:
            hh = ms.swing_highs[-1][1] > ms.swing_highs[-2][1]  # higher high
            hl = ms.swing_lows[-1][1] > ms.swing_lows[-2][1]    # higher low
            lh = ms.swing_highs[-1][1] < ms.swing_highs[-2][1]
            ll = ms.swing_lows[-1][1] < ms.swing_lows[-2][1]
            if hh and hl:
                ms.trend = "uptrend"
            elif lh and ll:
                ms.trend = "downtrend"

        # support and resistance from clustering swing points
        ms.supports = sorted([l for _, l in ms.swing_lows if l < price])[-3:]
        ms.resistances = sorted([h for _, h in ms.swing_highs if h > price])[:3]
        ms.nearest_support = ms.supports[-1] if ms.supports else price * 0.97
        ms.nearest_resistance = ms.resistances[0] if ms.resistances else price * 1.03
        return ms
    except Exception:
        return ms


# ---- candlestick patterns ----

def detect_candle_patterns(df):
    patterns = {"bullish": [], "bearish": []}
    try:
        if len(df) < 3:
            return patterns
        o, h, l, c = df["Open"].values, df["High"].values, df["Low"].values, df["Close"].values

        body = abs(c[-1] - o[-1])
        upper_wick = h[-1] - max(c[-1], o[-1])
        lower_wick = min(c[-1], o[-1]) - l[-1]
        total_range = h[-1] - l[-1]
        is_green = c[-1] > o[-1]
        if total_range == 0:
            return patterns

        # hammer
        if lower_wick > body * 2 and upper_wick < body * 0.5 and is_green:
            patterns["bullish"].append("Hammer")

        # shooting star
        if upper_wick > body * 2 and lower_wick < body * 0.5 and not is_green:
            patterns["bearish"].append("Shooting Star")

        # doji
        if body < total_range * 0.1:
            if c[-2] > o[-2]:
                patterns["bearish"].append("Doji after green")
            else:
                patterns["bullish"].append("Doji after red")

        # engulfing
        prev_body = abs(c[-2] - o[-2])
        if c[-2] < o[-2] and c[-1] > o[-1] and body > prev_body * 1.2:
            if c[-1] > o[-2] and o[-1] < c[-2]:
                patterns["bullish"].append("Bullish Engulfing")
        if c[-2] > o[-2] and c[-1] < o[-1] and body > prev_body * 1.2:
            if c[-1] < o[-2] and o[-1] > c[-2]:
                patterns["bearish"].append("Bearish Engulfing")

        # three soldiers / crows
        if all(c[-i] > o[-i] for i in range(1, 4)):
            patterns["bullish"].append("3 Green Soldiers")
        if all(c[-i] < o[-i] for i in range(1, 4)):
            patterns["bearish"].append("3 Red Crows")

        return patterns
    except Exception:
        return patterns


# ---- regime classification (overall market direction) ----

def classify_regime(regime_data):
    scores = []
    for ticker in cfg.REGIME_TICKERS:
        df = regime_data.get(ticker)
        if df is None:
            continue
        ind = compute_indicators(df)
        if ind is None:
            continue

        score = 0
        # ema alignment
        if ind.ema_fast > ind.ema_slow > ind.ema_trend:
            score += 2
        elif ind.ema_fast < ind.ema_slow < ind.ema_trend:
            score -= 2
        # price vs trend ema
        score += 1 if ind.price > ind.ema_trend else -1
        # macd
        score += 1 if ind.macd_hist > 0 else -1
        # rsi
        if ind.rsi > 55: score += 1
        elif ind.rsi < 45: score -= 1
        # di crossover
        score += 1 if ind.plus_di > ind.minus_di else -1
        scores.append(score)

    # vix
    vix_df = regime_data.get(cfg.VIX_TICKER)
    if vix_df is not None:
        vix = float(vix_df["Close"].iloc[-1])
        if vix < 14: scores.append(2)
        elif vix < 18: scores.append(1)
        elif vix < 25: scores.append(-1)
        elif vix < 35: scores.append(-2)
        else: scores.append(-3)

    if not scores:
        return "neutral"

    avg = np.mean(scores)
    if avg >= 3: return "strong_bull"
    elif avg >= 1: return "bull"
    elif avg <= -3: return "strong_bear"
    elif avg <= -1: return "bear"
    return "neutral"


# ---- scoring engine ----
# each timeframe gets scored on 14 indicator groups
# long and short are scored independently then we pick the stronger direction

def score_timeframe(ind, structure, fib, divergence, candles):
    lp, sp = 0.0, 0.0  # long points, short points
    mp = 0.0  # max possible points
    rl, rs = [], []  # reasons

    # 1. ema stack (2 pts)
    mp += 2
    if ind.ema_fast > ind.ema_slow > ind.ema_trend:
        lp += 2; rl.append("EMAs stacked bullish")
    elif ind.ema_fast < ind.ema_slow < ind.ema_trend:
        sp += 2; rs.append("EMAs stacked bearish")
    elif ind.ema_fast > ind.ema_slow: lp += 1
    elif ind.ema_fast < ind.ema_slow: sp += 1

    if ind.price > ind.ema_200: lp += 0.3
    else: sp += 0.3

    # 2. rsi (1.5 pts)
    mp += 1.5
    if ind.rsi < cfg.RSI_OVERSOLD:
        lp += 1.5; rl.append(f"RSI oversold {ind.rsi:.0f}")
    elif ind.rsi < 40: lp += 0.7
    elif ind.rsi > cfg.RSI_OVERBOUGHT:
        sp += 1.5; rs.append(f"RSI overbought {ind.rsi:.0f}")
    elif ind.rsi > 60: sp += 0.7

    if ind.rsi > ind.rsi_prev and ind.rsi < 60: lp += 0.3
    elif ind.rsi < ind.rsi_prev and ind.rsi > 40: sp += 0.3

    # 3. macd (1.5 pts)
    mp += 1.5
    if ind.macd_line > ind.macd_signal and ind.macd_hist > 0:
        lp += 1.5
        if ind.macd_hist > ind.macd_hist_prev:
            lp += 0.3; rl.append("MACD accelerating up")
        else:
            rl.append("MACD bullish")
    elif ind.macd_line < ind.macd_signal and ind.macd_hist < 0:
        sp += 1.5
        if ind.macd_hist < ind.macd_hist_prev:
            sp += 0.3; rs.append("MACD accelerating down")
        else:
            rs.append("MACD bearish")

    # 4. bollinger bands (1 pt)
    mp += 1
    if ind.bb_pct < 0.05:
        lp += 1; rl.append("Touching lower Bollinger Band")
    elif ind.bb_pct < 0.2: lp += 0.5
    elif ind.bb_pct > 0.95:
        sp += 1; rs.append("Touching upper Bollinger Band")
    elif ind.bb_pct > 0.8: sp += 0.5

    if ind.bb_width < 0.02:
        rl.append("BB squeeze — breakout imminent")
        rs.append("BB squeeze — breakdown imminent")

    # 5. stochastic (1 pt)
    mp += 1
    if ind.stoch_k < 20 and ind.stoch_k > ind.stoch_d:
        lp += 1; rl.append("Stochastic bullish cross from oversold")
    elif ind.stoch_k > 80 and ind.stoch_k < ind.stoch_d:
        sp += 1; rs.append("Stochastic bearish cross from overbought")

    # 6. adx trend strength (1.5 pts)
    mp += 1.5
    if ind.adx > cfg.ADX_TRENDING:
        if ind.plus_di > ind.minus_di:
            lp += 1.5; rl.append(f"Strong uptrend ADX={ind.adx:.0f}")
        else:
            sp += 1.5; rs.append(f"Strong downtrend ADX={ind.adx:.0f}")

    # 7. vwap (0.5 pts)
    mp += 0.5
    if ind.vwap > 0:
        if ind.price > ind.vwap:
            lp += 0.5; rl.append("Trading above VWAP")
        else:
            sp += 0.5; rs.append("Trading below VWAP")

    # 8. volume confirmation (1 pt)
    mp += 1
    if ind.volume_ratio > 1.5:
        if lp > sp:
            lp += 1; rl.append(f"Volume surge {ind.volume_ratio:.1f}x")
        else:
            sp += 1; rs.append(f"Volume surge {ind.volume_ratio:.1f}x")
    elif ind.volume_ratio < 0.5:
        lp *= 0.85; sp *= 0.85  # low volume = less conviction

    # 9. obv (0.5 pts)
    mp += 0.5
    if ind.obv_slope > 0.01:
        lp += 0.5; rl.append("OBV rising (accumulation)")
    elif ind.obv_slope < -0.01:
        sp += 0.5; rs.append("OBV falling (distribution)")

    # 10. market structure (1.5 pts)
    mp += 1.5
    if structure.trend == "uptrend":
        lp += 1.5; rl.append("Higher highs & higher lows")
    elif structure.trend == "downtrend":
        sp += 1.5; rs.append("Lower highs & lower lows")

    # 11. fibonacci zones (1.5 pts)
    mp += 1.5
    if fib.current_zone == "golden_zone":
        if fib.trend == "up":
            lp += 1.5; rl.append("In Fibonacci golden zone — ideal buy")
        else:
            sp += 1.5; rs.append("In Fibonacci golden zone — ideal short")
    elif fib.current_zone == "discount":
        if fib.trend == "up": lp += 1.0; rl.append("Deep Fibonacci discount zone")
        else: sp += 1.0
    elif fib.current_zone == "danger":
        if fib.trend == "up":
            sp += 0.5; rs.append("Below 78.6% Fib — uptrend breaking")
        else: lp += 0.5

    # 12. divergences (2 pts) - one of the strongest reversal signals
    mp += 2
    if divergence.bullish_rsi:
        lp += 2; rl.append("RSI bullish divergence")
    if divergence.bearish_rsi:
        sp += 2; rs.append("RSI bearish divergence")
    if divergence.bullish_macd:
        lp += 1.5; rl.append("MACD bullish divergence")
    if divergence.bearish_macd:
        sp += 1.5; rs.append("MACD bearish divergence")
    if divergence.hidden_bull:
        lp += 1; rl.append("Hidden bullish divergence")
    if divergence.hidden_bear:
        sp += 1; rs.append("Hidden bearish divergence")

    # 13. candle patterns (1 pt)
    mp += 1
    if candles["bullish"]:
        lp += min(len(candles["bullish"]) * 0.5, 1.0)
        for p in candles["bullish"][:2]: rl.append(f"Candle: {p}")
    if candles["bearish"]:
        sp += min(len(candles["bearish"]) * 0.5, 1.0)
        for p in candles["bearish"][:2]: rs.append(f"Candle: {p}")

    # 14. momentum (0.5 pts)
    mp += 0.5
    if ind.momentum_score > 1.0:
        lp += 0.5; rl.append(f"Strong upward momentum ({ind.momentum_score:.1f}%)")
    elif ind.momentum_score < -1.0:
        sp += 0.5; rs.append(f"Strong downward momentum ({ind.momentum_score:.1f}%)")

    # normalize to 0-1
    long_score = min(lp / mp, 1.0) if mp > 0 else 0
    short_score = min(sp / mp, 1.0) if mp > 0 else 0
    return {"long_score": long_score, "short_score": short_score, "reasons_long": rl, "reasons_short": rs}


# ---- session detection ----

def get_session():
    from datetime import datetime
    import pytz
    et = pytz.timezone("US/Eastern")
    now = datetime.now(et)
    hour = now.hour + now.minute / 60.0

    if hour < cfg.PREMARKET_START: return "closed"
    elif hour < cfg.MARKET_OPEN: return "premarket"
    elif hour < cfg.MARKET_CLOSE: return "market"
    elif hour < cfg.AFTERHOURS_END: return "afterhours"
    return "closed"


# ---- composite scoring across all timeframes ----

def compute_composite_score(ticker, regime, news_sentiment=0.0):
    """
    the big one - runs analysis across all timeframes, weights them,
    applies regime/news adjustments, computes entry/stop/targets.
    returns a Signal or None if nothing worth trading.
    """
    tf_results = {}
    all_rl, all_rs = [], []
    weighted_long, weighted_short, total_weight = 0.0, 0.0, 0.0
    latest_ind = None
    latest_structure = None
    latest_fib = None
    warnings = []

    for interval, params in cfg.TIMEFRAMES.items():
        df = fetch_data(ticker, interval, params["period"])
        if df is None:
            continue

        ind = compute_indicators(df)
        if ind is None:
            continue

        structure = detect_structure(df)
        fib = compute_fibonacci(df, ind.price)
        divergence = detect_divergences(df, ind)
        candles = detect_candle_patterns(df)
        scores = score_timeframe(ind, structure, fib, divergence, candles)

        w = params["weight"]
        weighted_long += scores["long_score"] * w
        weighted_short += scores["short_score"] * w
        total_weight += w

        tf_results[interval] = {"long": round(scores["long_score"], 3), "short": round(scores["short_score"], 3)}
        all_rl.extend([f"[{interval}] {r}" for r in scores["reasons_long"]])
        all_rs.extend([f"[{interval}] {r}" for r in scores["reasons_short"]])

        # keep the 5m/15m data for level calculations since those are our primary timeframes
        if interval in ("5m", "15m"):
            latest_ind = ind
            latest_structure = structure
            latest_fib = fib

    if total_weight == 0 or latest_ind is None:
        return None

    long_c = weighted_long / total_weight
    short_c = weighted_short / total_weight

    # pick direction
    if long_c > short_c and long_c > 0.25:
        side, score, reasons = "long", long_c, all_rl
    elif short_c > long_c and short_c > 0.25:
        side, score, reasons = "short", short_c, all_rs
    else:
        return None  # no clear direction

    # regime alignment bonus/penalty
    aligned = (side == "long" and regime in ("bull", "strong_bull")) or \
              (side == "short" and regime in ("bear", "strong_bear"))
    against = (side == "long" and regime in ("bear", "strong_bear")) or \
              (side == "short" and regime in ("bull", "strong_bull"))

    if aligned:
        score = min(score * 1.15, 1.0)
        reasons.append(f"Market regime supports this ({regime})")
    elif against:
        score *= 0.70
        reasons.append(f"Going AGAINST market regime ({regime})")
        warnings.append("Trading against the overall market direction")

    # news sentiment adjustment
    if cfg.NEWS_ENABLED and abs(news_sentiment) > 0.1:
        news_boost = news_sentiment * cfg.NEWS_WEIGHT
        if (side == "long" and news_sentiment > 0) or (side == "short" and news_sentiment < 0):
            score = min(score + abs(news_boost), 1.0)
            word = "positive" if news_sentiment > 0 else "negative"
            reasons.append(f"News sentiment is {word} ({news_sentiment:+.2f})")
        elif (side == "long" and news_sentiment < -0.3) or (side == "short" and news_sentiment > 0.3):
            score *= 0.85
            warnings.append("News sentiment conflicts with technical signal")

    # after hours penalty
    session = get_session()
    if session in ("premarket", "afterhours"):
        score *= cfg.AFTER_HOURS_SPREAD_PENALTY
        warnings.append("After-hours — wider spreads, less liquidity")

    # compute entry, stop, targets
    atr = latest_ind.atr
    price = latest_ind.price
    fib = latest_fib
    ms = latest_structure

    if side == "long":
        entry = price
        stop = max(price - atr * 1.5, ms.nearest_support - atr * 0.3)
        target1 = price + atr * 2
        if fib and fib.nearest_resistance > price:
            target1 = max(target1, fib.nearest_resistance)
        target2 = price + atr * 4
        if ms.nearest_resistance > target1:
            target2 = ms.nearest_resistance
    else:
        entry = price
        stop = min(price + atr * 1.5, ms.nearest_resistance + atr * 0.3)
        target1 = price - atr * 2
        if fib and fib.nearest_support < price:
            target1 = min(target1, fib.nearest_support)
        target2 = price - atr * 4
        if ms.nearest_support < target1:
            target2 = ms.nearest_support

    risk = abs(entry - stop)
    reward = abs(target1 - entry)
    rr = reward / risk if risk > 0 else 0

    # risk/money calculations
    risk_per_unit = risk * cfg.CFD_POINT_VALUE
    risk_dollars = cfg.ACCOUNT_BALANCE * (cfg.RISK_PER_TRADE_PCT / 100)
    potential_profit = risk_dollars * rr

    if rr < 1.5:
        score *= 0.75
        warnings.append(f"Risk/reward is only {rr:.1f}:1 (want 2:1+)")

    leveraged_risk_pct = (risk / price * cfg.LEVERAGE) if price > 0 else 0
    if leveraged_risk_pct > 0.10:
        warnings.append(f"High leveraged risk: {leveraged_risk_pct:.0%} of position")
    if latest_ind.volatility_rank > 0.9:
        warnings.append("Volatility is extremely high — tighten size")

    # fib context for the alert message
    fib_context = ""
    if fib:
        zone_text = {
            "golden_zone": "Price is in the Fibonacci golden zone (38-62% retracement) — sweet spot for entries",
            "discount": "Price is in a deep pullback zone — could be a bargain or a trend break",
            "extended": "Price is extended beyond the last swing — careful of pullbacks",
        }
        fib_context = zone_text.get(fib.current_zone, "")

    key_levels = {
        "nearest_support": round(ms.nearest_support, 2),
        "nearest_resistance": round(ms.nearest_resistance, 2),
    }
    if fib and fib.levels:
        key_levels["fib_382"] = fib.levels.get(0.382, 0)
        key_levels["fib_500"] = fib.levels.get(0.5, 0)
        key_levels["fib_618"] = fib.levels.get(0.618, 0)

    return Signal(
        ticker=ticker, side=side, score=round(score, 3),
        entry=round(entry, 2), stop=round(stop, 2),
        target1=round(target1, 2), target2=round(target2, 2),
        risk_reward=round(rr, 2), risk_dollars=round(risk_dollars, 2),
        potential_profit=round(potential_profit, 2), atr=round(atr, 2),
        regime=regime, session=session, news_sentiment=round(news_sentiment, 2),
        reasons=reasons, warnings=warnings, timeframe_scores=tf_results,
        fib_context=fib_context, key_levels=key_levels,
    )
