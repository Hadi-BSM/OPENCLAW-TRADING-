"""
scrapes news from yahoo finance rss and finviz,
runs sentiment analysis using textblob + custom financial word lists.
returns a score from -1 (very negative) to +1 (very positive) per ticker.
"""

import time
import logging
import re
import feedparser
import requests
from bs4 import BeautifulSoup
from textblob import TextBlob
import config as cfg

log = logging.getLogger("openclaw.news")

# simple in-memory cache: ticker -> (timestamp, score, headlines)
_cache = {}

# these come up a lot in financial news and textblob doesnt weight them properly
POSITIVE_WORDS = {
    "upgrade", "upgraded", "beat", "beats", "exceeds", "exceeded",
    "outperform", "buy", "bullish", "surge", "rally", "soars",
    "profit", "growth", "record", "breakthrough", "positive",
    "gains", "raises", "dividend", "expansion", "strong", "upside",
    "accelerate", "momentum", "boom",
}

NEGATIVE_WORDS = {
    "downgrade", "downgraded", "miss", "misses", "missed",
    "underperform", "sell", "bearish", "crash", "plunge", "drops",
    "loss", "decline", "weak", "warning", "warns", "layoff", "cut",
    "recall", "lawsuit", "investigation", "fraud", "bankruptcy",
    "default", "downside", "slump", "recession", "slowdown",
}

# these are worth extra weight
STRONG_POSITIVE = {"massive beat", "blowout earnings", "all-time high", "price target raised", "strong buy"}
STRONG_NEGATIVE = {"massive miss", "profit warning", "sec investigation", "price target cut", "class action"}


def _fetch_yahoo_rss(ticker):
    headlines = []
    try:
        url = f"https://feeds.finance.yahoo.com/rss/2.0/headline?s={ticker}&region=US&lang=en-US"
        resp = requests.get(url, timeout=cfg.NEWS_FETCH_TIMEOUT)
        if resp.status_code != 200:
            return headlines
        feed = feedparser.parse(resp.text)
        for entry in feed.entries[:10]:
            headlines.append({
                "title": entry.get("title", ""),
                "summary": entry.get("summary", ""),
                "source": "Yahoo Finance",
            })
    except (requests.Timeout, requests.ConnectionError):
        log.debug(f"yahoo rss timeout for {ticker}")
    except Exception as e:
        log.debug(f"yahoo rss failed for {ticker}: {e}")
    return headlines


def _fetch_finviz_news(ticker):
    headlines = []
    try:
        url = f"https://finviz.com/quote.ashx?t={ticker}"
        resp = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=cfg.NEWS_FETCH_TIMEOUT)
        if resp.status_code != 200:
            return headlines
        soup = BeautifulSoup(resp.text, "html.parser")
        table = soup.find(id="news-table")
        if table is None:
            return headlines
        for row in table.find_all("tr")[:10]:
            a = row.find("a")
            if a:
                headlines.append({"title": a.text.strip(), "summary": "", "source": "Finviz"})
    except (requests.Timeout, requests.ConnectionError):
        log.debug(f"finviz timeout for {ticker}")
    except Exception as e:
        log.debug(f"finviz failed for {ticker}: {e}")
    return headlines


def _analyze(headlines):
    """score a list of headlines. returns (float score, list of annotated headlines)"""
    if not headlines:
        return 0.0, []

    scores = []
    annotated = []

    for item in headlines:
        text = f"{item['title']} {item.get('summary', '')}".strip()
        if not text:
            continue

        text_lower = text.lower()
        base = TextBlob(text).sentiment.polarity  # -1 to 1

        # count financial keywords
        words = set(re.findall(r'\w+', text_lower))
        pos = len(words & POSITIVE_WORDS)
        neg = len(words & NEGATIVE_WORDS)

        for phrase in STRONG_POSITIVE:
            if phrase in text_lower: pos += 3
        for phrase in STRONG_NEGATIVE:
            if phrase in text_lower: neg += 3

        # blend textblob with our financial word scoring
        combined = base * 0.4 + (pos - neg) * 0.15 * 0.6
        combined = max(-1.0, min(1.0, combined))
        scores.append(combined)

        if abs(combined) > 0.15:
            emoji = "🟢" if combined > 0 else "🔴"
            annotated.append(f"{emoji} {item['title'][:80]}")

    if not scores:
        return 0.0, []

    # weight recent headlines more (first = most recent from rss)
    weights = [1.0 / (i + 1) for i in range(len(scores))]
    total = sum(weights)
    final = sum(s * w for s, w in zip(scores, weights)) / total
    return round(final, 3), annotated[:5]


def get_news_sentiment(ticker):
    """
    returns (score, headlines). uses cache. 
    will never block for more than NEWS_FETCH_TIMEOUT * 2 seconds.
    returns (0.0, []) if anything goes wrong.
    """
    now = time.time()

    if ticker in _cache:
        ts, score, headlines = _cache[ticker]
        if now - ts < cfg.NEWS_CACHE_SECONDS:
            return score, headlines

    try:
        all_headlines = _fetch_yahoo_rss(ticker) + _fetch_finviz_news(ticker)
        score, annotated = _analyze(all_headlines)
        _cache[ticker] = (now, score, annotated)
        return score, annotated
    except Exception as e:
        log.debug(f"news failed for {ticker}: {e}")
        return 0.0, []


def get_market_news_summary():
    """overall market sentiment from SPY/QQQ news"""
    all_scores = []
    headlines = []
    for t in ["SPY", "QQQ"]:
        score, h = get_news_sentiment(t)
        all_scores.append(score)
        headlines.extend(h[:2])

    if not all_scores:
        return "No market news available"

    avg = sum(all_scores) / len(all_scores)
    if avg > 0.3: mood = "🟢 Positive"
    elif avg > 0.1: mood = "🟢 Slightly positive"
    elif avg < -0.3: mood = "🔴 Negative"
    elif avg < -0.1: mood = "🔴 Slightly negative"
    else: mood = "⚪ Neutral"

    lines = [f"*Market News Mood:* {mood} ({avg:+.2f})\n"]
    for h in headlines[:4]:
        lines.append(f"  {h}")
    return "\n".join(lines)
