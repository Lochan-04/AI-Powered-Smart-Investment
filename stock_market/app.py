import os, re, logging, traceback
from datetime import datetime, timezone, timedelta
from functools import lru_cache
import json
import time
import threading
from pathlib import Path

from flask import Flask, jsonify, request, Response, redirect, url_for, send_file
from flask_login import LoginManager, login_required, current_user
import numpy as np, pandas as pd, yfinance as yf, requests
from textblob import TextBlob
import io

from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping

from models import db, User, Watchlist, Portfolio, PriceAlert
from routes.auth import auth as auth_bp
from routes.main import main as main_bp

# ─────────────────────────────────────────────
#  Configuration
# ─────────────────────────────────────────────
basedir = os.path.abspath(os.path.dirname(__file__))
MODEL_PATH = os.path.join(basedir, "lstm_model.h5")
LOOKBACK = 30
DEFAULT_HORIZON = 14
NEWSAPI_KEY = os.getenv("NEWSAPI_KEY")
ALPHA_VANTAGE_KEY = os.getenv("ALPHA_VANTAGE_KEY")
MAX_NEWS = 8
TICKER_RE = re.compile(r"^[A-Za-z0-9.\-]+$")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("smart-invest")

# ─────────────────────────────────────────────
#  Flask app
# ─────────────────────────────────────────────
app = Flask(__name__)

# ─────────────────────────────────────────────
#  Database config  ← THIS IS WHERE DB IS SET UP
#  SQLite file will be created at:
#    instance/smartinvest.db   (auto-created on first run)
#  To reset DB: delete that file and restart.
#  To use a different DB: change DATABASE_URL env var.
# ─────────────────────────────────────────────
basedir = os.path.abspath(os.path.dirname(__file__))
app.config['SECRET_KEY'] = os.getenv('SECRET_KEY', 'dev-secret-change-in-production-xyz')
app.config['SQLALCHEMY_DATABASE_URI'] = os.getenv('DATABASE_URL', 'sqlite:///' + os.path.join(basedir, 'smartinvest.db'))
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False  # silences a noisy warning
app.config['REMEMBER_COOKIE_DURATION'] = timedelta(days=30)

# Bind SQLAlchemy to this Flask app (db object comes from models.py)
db.init_app(app)

login_manager = LoginManager()
login_manager.init_app(app)
login_manager.login_view = 'auth.login'
login_manager.login_message = 'Please log in to access the dashboard.'
login_manager.login_message_category = 'info'

@login_manager.user_loader
def load_user(user_id):
    return User.query.get(int(user_id))

# Register blueprints
app.register_blueprint(auth_bp)
app.register_blueprint(main_bp)

# Create all DB tables on startup.
# → First run : creates smartinvest.db + all 4 tables automatically.
# → Later runs: file already exists, this does nothing (no data lost).
with app.app_context():
    db.create_all()

# ─────────────────────────────────────────────
#  Background jobs / cached daily summary
# ─────────────────────────────────────────────
SUMMARY_CACHE_PATH = Path(__file__).resolve().parent / "daily_summary_cache.json"
_summary_lock = threading.Lock()
_last_summary = None  # dict
_last_summary_at = None  # iso str

def _load_summary_cache():
    global _last_summary, _last_summary_at
    try:
        if SUMMARY_CACHE_PATH.exists():
            data = json.loads(SUMMARY_CACHE_PATH.read_text(encoding="utf-8"))
            if isinstance(data, dict) and "gainers" in data and "losers" in data:
                _last_summary = data
                _last_summary_at = data.get("as_of")
    except Exception:
        pass

def _save_summary_cache(payload: dict):
    try:
        SUMMARY_CACHE_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    except Exception:
        pass

def compute_daily_summary_payload():
    # same logic as /api/daily-summary but stored + reused
    universe = [s["symbol"] for s in POPULAR_STOCKS[:40]]
    changes = []
    for sym in universe:
        try:
            h = yf.Ticker(sym).history(period="5d")
            if h is None or len(h) < 2:
                continue
            last = float(h["Close"].iloc[-1])
            prev = float(h["Close"].iloc[-2])
            chg = ((last - prev) / prev) * 100 if prev else 0.0
            changes.append({"symbol": sym, "change_pct": round(chg, 2), "last_price": round(last, 2), "currency": get_currency(sym)})
        except Exception:
            continue
    changes.sort(key=lambda x: x["change_pct"], reverse=True)
    payload = {
        "gainers": changes[:5],
        "losers": list(reversed(changes[-5:]))[:5],
        "as_of": datetime.now(timezone.utc).isoformat(),
    }
    return payload

def refresh_daily_summary_cache():
    global _last_summary, _last_summary_at
    payload = compute_daily_summary_payload()
    with _summary_lock:
        _last_summary = payload
        _last_summary_at = payload.get("as_of")
        _save_summary_cache(payload)
    return payload

def _start_scheduler_once():
    # Runs in a lightweight thread; avoids hard dependency if package missing.
    try:
        from apscheduler.schedulers.background import BackgroundScheduler
        from apscheduler.triggers.cron import CronTrigger
    except Exception:
        log.info("APScheduler not installed; daily summary will be computed on-demand.")
        return

    scheduler = BackgroundScheduler(timezone="UTC")

    def _job():
        try:
            with app.app_context():
                refresh_daily_summary_cache()
                log.info("Daily summary cache refreshed.")
        except Exception as e:
            log.warning("Daily summary refresh failed: %s", e)

    # 00:30 UTC daily (adjust as needed)
    scheduler.add_job(_job, CronTrigger(hour=0, minute=30), id="daily_summary", replace_existing=True)
    scheduler.start()
    log.info("Background scheduler started.")

_load_summary_cache()
try:
    # Warm cache at startup (best-effort; doesn't fail app)
    with app.app_context():
        if _last_summary is None:
            refresh_daily_summary_cache()
except Exception:
    pass
try:
    _start_scheduler_once()
except Exception:
    pass

# ─────────────────────────────────────────────
#  Stock data (unchanged from original)
# ─────────────────────────────────────────────
POPULAR_STOCKS = [
    {"symbol": "AAPL",  "name": "Apple Inc.",              "sector": "Technology"},
    {"symbol": "MSFT",  "name": "Microsoft Corporation",   "sector": "Technology"},
    {"symbol": "GOOGL", "name": "Alphabet Inc.",            "sector": "Technology"},
    {"symbol": "AMZN",  "name": "Amazon.com Inc.",          "sector": "Consumer Cyclical"},
    {"symbol": "TSLA",  "name": "Tesla Inc.",               "sector": "Automotive"},
    {"symbol": "META",  "name": "Meta Platforms Inc.",      "sector": "Communication Services"},
    {"symbol": "NVDA",  "name": "NVIDIA Corporation",       "sector": "Technology"},
    {"symbol": "NFLX",  "name": "Netflix Inc.",             "sector": "Communication Services"},
    {"symbol": "JPM",   "name": "JPMorgan Chase & Co.",     "sector": "Financial Services"},
    {"symbol": "V",     "name": "Visa Inc.",                "sector": "Financial Services"},
    {"symbol": "JNJ",   "name": "Johnson & Johnson",        "sector": "Healthcare"},
    {"symbol": "WMT",   "name": "Walmart Inc.",             "sector": "Consumer Defensive"},
    {"symbol": "PG",    "name": "Procter & Gamble",         "sector": "Consumer Defensive"},
    {"symbol": "MA",    "name": "Mastercard Inc.",          "sector": "Financial Services"},
    {"symbol": "DIS",   "name": "Walt Disney Co.",          "sector": "Communication Services"},
    {"symbol": "BAC",   "name": "Bank of America",          "sector": "Financial Services"},
    {"symbol": "XOM",   "name": "Exxon Mobil Corp.",        "sector": "Energy"},
    {"symbol": "HD",    "name": "Home Depot Inc.",          "sector": "Consumer Cyclical"},
    {"symbol": "PYPL",  "name": "PayPal Holdings",          "sector": "Financial Services"},
    {"symbol": "CSCO",  "name": "Cisco Systems",            "sector": "Technology"},
    {"symbol": "ADBE",  "name": "Adobe Inc.",               "sector": "Technology"},
    {"symbol": "AMD",   "name": "Advanced Micro Devices",   "sector": "Technology"},
    {"symbol": "INTC",  "name": "Intel Corporation",        "sector": "Technology"},
    {"symbol": "HDFCBANK.NS",  "name": "HDFC Bank",                "sector": "Financial Services"},
    {"symbol": "RELIANCE.NS",  "name": "Reliance Industries",      "sector": "Energy"},
    {"symbol": "TCS.NS",       "name": "TCS",                      "sector": "Technology"},
    {"symbol": "INFY.NS",      "name": "Infosys",                  "sector": "Technology"},
    {"symbol": "ICICIBANK.NS", "name": "ICICI Bank",               "sector": "Financial Services"},
    {"symbol": "SBIN.NS",      "name": "State Bank of India",      "sector": "Financial Services"},
    {"symbol": "ITC.NS",       "name": "ITC",                      "sector": "Consumer Defensive"},
    {"symbol": "WIPRO.NS",     "name": "Wipro",                    "sector": "Technology"},
    {"symbol": "ADANIENT.NS",  "name": "Adani Enterprises",        "sector": "Conglomerate"},
    {"symbol": "BAJFINANCE.NS","name": "Bajaj Finance",            "sector": "Financial Services"},
    {"symbol": "HINDUNILVR.NS","name": "Hindustan Unilever",       "sector": "Consumer Defensive"},
    {"symbol": "BHARTIARTL.NS","name": "Bharti Airtel",            "sector": "Communication Services"},
    {"symbol": "KOTAKBANK.NS", "name": "Kotak Mahindra Bank",      "sector": "Financial Services"},
    {"symbol": "LT.NS",        "name": "Larsen & Toubro",          "sector": "Industrials"},
    {"symbol": "AXISBANK.NS",  "name": "Axis Bank",                "sector": "Financial Services"},
    {"symbol": "ASIANPAINT.NS","name": "Asian Paints",             "sector": "Basic Materials"},
    {"symbol": "MARUTI.NS",    "name": "Maruti Suzuki",            "sector": "Automotive"},
    {"symbol": "TITAN.NS",     "name": "Titan Company",            "sector": "Consumer Cyclical"},
    {"symbol": "NTPC.NS",      "name": "NTPC Limited",             "sector": "Utilities"},
    {"symbol": "TATAMOTORS.NS","name": "Tata Motors",              "sector": "Automotive"},
    {"symbol": "SUNPHARMA.NS", "name": "Sun Pharmaceutical",       "sector": "Healthcare"},
    {"symbol": "HCLTECH.NS",   "name": "HCL Technologies",         "sector": "Technology"},
    {"symbol": "TATASTEEL.NS", "name": "Tata Steel",               "sector": "Materials"},
    {"symbol": "COALINDIA.NS", "name": "Coal India",               "sector": "Energy"},
    {"symbol": "DRREDDY.NS",   "name": "Dr. Reddy's Laboratories", "sector": "Healthcare"},
    {"symbol": "CIPLA.NS",     "name": "Cipla",                    "sector": "Healthcare"},
    {"symbol": "LTIM.NS",      "name": "LTI Mindtree",             "sector": "Technology"},
]

POS_WORDS = {"good","up","positive","gain","bull","beat","surge","rise","optimistic","upgrade","soared","strong","growth","profit","success","win","high","record","breakthrough","innovative","leader","exceed","outperform","rally","boom","thrive","flourish","prosper","expand","increase","soar","jump","climb","advance","improve","recover","rebound"}
NEG_WORDS = {"bad","down","negative","loss","bear","miss","sell","drop","plummet","pessimistic","downgrade","weak","decline","fall","crash","slump","trouble","worry","risk","danger","crisis","fail","bankrupt","cut","reduce","layoff","fire","fraud","scandal","investigation","lawsuit","debt","default","bankruptcy","recession","downturn","volatile","uncertain","uncertainty","fear","panic","selloff","plunge","tumble","slide","dip","slowdown","contraction","shrink","deteriorate","worsen"}

# ─────────────────────────────────────────────
#  Sentiment helpers (unchanged)
# ─────────────────────────────────────────────

@lru_cache(maxsize=1)
def _vader():
    try:
        import nltk
        try:
            nltk.data.find("sentiment/vader_lexicon.zip")
        except LookupError:
            nltk.download("vader_lexicon", quiet=True)
        from nltk.sentiment.vader import SentimentIntensityAnalyzer
        return SentimentIntensityAnalyzer()
    except Exception:
        return None


def headline_impact_tag(text):
    """
    Returns: (tag, score) where tag in Bullish/Bearish/Neutral.
    Uses NLTK VADER if available; falls back to TextBlob polarity.
    """
    text = (text or "").strip()
    if not text:
        return "Neutral", 0.0
    sia = _vader()
    if sia is not None:
        s = float(sia.polarity_scores(text).get("compound", 0.0))
    else:
        s = float(TextBlob(text).sentiment.polarity)
    if s >= 0.2:
        return "Bullish", round(s, 3)
    if s <= -0.2:
        return "Bearish", round(s, 3)
    return "Neutral", round(s, 3)

def price_based_sentiment(prices_array):
    arr = np.array(prices_array, dtype="float32")
    if len(arr) < 5: return 0.0
    current = float(arr[-1])
    ref5  = float(arr[-6])  if len(arr) > 6  else current
    ref20 = float(arr[-21]) if len(arr) > 21 else float(arr[0])
    mom5  = (current - ref5)  / (ref5  + 1e-9)
    mom20 = (current - ref20) / (ref20 + 1e-9)
    delta = pd.Series(arr).diff()
    gain  = delta.clip(lower=0).rolling(14).mean()
    loss  = (-delta.clip(upper=0)).rolling(14).mean()
    rs    = gain / loss.replace(0, np.nan)
    rsi_val = float(100 - (100 / (1 + rs.iloc[-1]))) if not pd.isna(rs.iloc[-1]) else 50.0
    rsi_sentiment = -(rsi_val - 50) / 50
    ma10 = float(pd.Series(arr).rolling(10).mean().iloc[-1]) if len(arr) >= 10 else current
    ma30 = float(pd.Series(arr).rolling(30).mean().iloc[-1]) if len(arr) >= 30 else current
    ma_sent = np.tanh((ma10 - ma30) / (ma30 + 1e-9) * 10)
    if len(arr) >= 20:
        returns = pd.Series(arr[-20:]).pct_change().dropna()
        vol_sent = -min(float(returns.std()) * 10, 1.0)
    else:
        vol_sent = 0.0
    window = arr[-20:] if len(arr) >= 20 else arr
    x = np.arange(len(window), dtype="float32")
    slope = float(np.polyfit(x, window, 1)[0])
    trend_sent = np.tanh(slope / (float(np.mean(window)) + 1e-9) * 50)
    score = mom5*0.20 + mom20*0.15 + rsi_sentiment*0.20 + ma_sent*0.20 + vol_sent*0.10 + trend_sent*0.15
    return round(float(np.clip(score, -1.0, 1.0)), 3)


def advanced_sentiment_score(texts, prices_array=None):
    price_sent = 0.0
    if prices_array is not None and len(prices_array) > 5:
        price_sent = price_based_sentiment(prices_array)
    if isinstance(texts, str): texts = [texts]
    text_scores, real_news_count = [], 0
    GENERIC_PHRASES = {"market data","system","company profile","investors weigh macroeconomic","being analyzed"}
    for text in texts:
        if not text or len(text.strip()) < 5: continue
        text_lower = text.lower()
        if not any(p in text_lower for p in GENERIC_PHRASES): real_news_count += 1
        blob = TextBlob(text)
        polarity = blob.sentiment.polarity
        words_in_text = set(re.findall(r'\b\w+\b', text_lower))
        pos_count = len(words_in_text & POS_WORDS)
        neg_count = len(words_in_text & NEG_WORDS)
        total_kw = pos_count + neg_count
        keyword_score = (pos_count - neg_count) / total_kw if total_kw > 0 else 0.0
        text_scores.append((polarity * 0.6) + (keyword_score * 0.4))
    text_sent = round(sum(text_scores) / len(text_scores), 3) if text_scores else 0.0
    if real_news_count >= 3:   final = (text_sent * 0.50) + (price_sent * 0.50)
    elif real_news_count >= 1: final = (text_sent * 0.30) + (price_sent * 0.70)
    else:                      final = price_sent
    return round(float(np.clip(final, -1.0, 1.0)), 3)


def get_sentiment_label(score):
    if score >= 0.35: return "Very Positive"
    if score >= 0.10: return "Positive"
    if score >= -0.10: return "Neutral"
    if score >= -0.35: return "Negative"
    return "Very Negative"


def fetch_news(ticker):
    news_items = []
    try:
        yf_news = yf.Ticker(ticker).news or []
        for item in yf_news[:MAX_NEWS]:
            content = item.get("content", {})
            title = content.get("title", "") or item.get("title", "")
            url   = content.get("canonicalUrl", {}).get("url", "") or item.get("link", "")
            src   = content.get("provider", {}).get("displayName", "") or item.get("publisher", "")
            pub   = content.get("pubDate", "") or item.get("providerPublishTime", "")
            if isinstance(pub, (int, float)):
                pub = datetime.fromtimestamp(pub, tz=timezone.utc).isoformat()
            if title:
                news_items.append({"title": title, "url": url, "source": src, "publishedAt": pub})
    except Exception as e:
        log.warning("yfinance news failed for %s: %s", ticker, e)
    if news_items: return news_items[:MAX_NEWS]
    if NEWSAPI_KEY:
        try:
            r = requests.get("https://newsapi.org/v2/everything",
                params={"q": ticker, "pageSize": MAX_NEWS, "sortBy": "publishedAt", "language": "en", "apiKey": NEWSAPI_KEY},
                timeout=10)
            if r.ok:
                for a in r.json().get("articles", []):
                    title = a.get("title")
                    if not title or title == "[Removed]": continue
                    news_items.append({"title": title, "url": a.get("url",""), "source": a.get("source",{}).get("name",""), "publishedAt": a.get("publishedAt","")})
                if news_items: return news_items[:MAX_NEWS]
        except Exception as e:
            log.warning("NewsAPI failed: %s", e)
    try:
        info = yf.Ticker(ticker).info
        summary = info.get("longBusinessSummary", "")
        recent_change = info.get("52WeekChange", 0) or 0
        now = datetime.now(timezone.utc).isoformat()
        fallback = []
        if summary:
            fallback.append({"title": summary[:200], "url": "", "source": "Company Profile", "publishedAt": now})
        if recent_change > 0.1:
            fallback.append({"title": f"{ticker} stock has risen {recent_change*100:.1f}% over the past year", "url": "", "source": "Market Data", "publishedAt": now})
        elif recent_change < -0.1:
            fallback.append({"title": f"{ticker} stock has fallen {abs(recent_change*100):.1f}% over the past year", "url": "", "source": "Market Data", "publishedAt": now})
        else:
            fallback.append({"title": f"{ticker} stock has remained relatively flat over the past year", "url": "", "source": "Market Data", "publishedAt": now})
        if fallback: return fallback
    except Exception as e:
        log.warning("Fallback news failed for %s: %s", ticker, e)
    now = datetime.now(timezone.utc).isoformat()
    return [
        {"title": f"Market data for {ticker} is being analyzed", "url": "", "source": "System", "publishedAt": now},
        {"title": "Investors weigh macroeconomic factors", "url": "", "source": "System", "publishedAt": now},
    ]


def get_stock_info(ticker):
    try:
        info = yf.Ticker(ticker).info
        return {
            "sector": info.get("sector", "N/A"),
            "industry": info.get("industry", "N/A"),
            "marketCap": info.get("marketCap", 0),
            "peRatio": info.get("trailingPE", 0),
            "dividendYield": info.get("dividendYield", 0) * 100 if info.get("dividendYield") else 0,
            "52WeekHigh": info.get("fiftyTwoWeekHigh", 0),
            "52WeekLow": info.get("fiftyTwoWeekLow", 0),
            "volume": info.get("volume", 0),
            "avgVolume": info.get("averageVolume", 0)
        }
    except Exception as e:
        log.warning("get_stock_info failed for %s: %s", ticker, e)
        return {}


def get_currency(ticker):
    t = ticker.upper()
    return "INR" if (t.endswith(".NS") or t.endswith(".BO")) else "USD"


def get_latest_close(ticker):
    hist = yf.Ticker(ticker).history(period="5d")
    if hist is None or len(hist) == 0:
        return None
    return float(hist["Close"].iloc[-1])

def get_company_display_name(ticker: str):
    t = (ticker or "").strip().upper()
    if not t:
        return None
    try:
        info = yf.Ticker(t).info or {}
        return info.get("shortName") or info.get("longName") or info.get("displayName") or None
    except Exception:
        return None


# ─────────────────────────────────────────────
#  LSTM Model
# ─────────────────────────────────────────────
class PriceModel:
    def __init__(self, path=MODEL_PATH, lookback=LOOKBACK):
        self.path = path
        self.lookback = lookback
        self.model = None
        if os.path.exists(path):
            try:
                self.model = load_model(path, compile=False)
                log.info("Loaded model from %s", path)
            except Exception as e:
                log.warning("Model load failed: %s", e)

    def _prep(self, series):
        arr = np.array(series, dtype="float32")
        X, y = [], []
        for i in range(len(arr) - self.lookback):
            X.append(arr[i:i+self.lookback])
            y.append(arr[i+self.lookback])
        return np.array(X).reshape(-1, self.lookback, 1), np.array(y)

    def train(self, series, epochs=20):
        X, y = self._prep(series)
        if len(X) < 20: raise ValueError("Not enough data")
        m = Sequential([
            LSTM(100, return_sequences=True, input_shape=(self.lookback, 1)),
            Dropout(0.2), LSTM(80), Dropout(0.2),
            Dense(40, activation="relu"), Dense(1)
        ])
        m.compile(optimizer="adam", loss="mse", metrics=["mae"])
        m.fit(X, y, epochs=epochs, batch_size=16,
              callbacks=[EarlyStopping(monitor="loss", patience=5, restore_best_weights=True)], verbose=0)
        m.save(self.path)
        self.model = m

    def forecast(self, series, horizon):
        arr = np.array(series, dtype="float32")
        price_min, price_max = float(arr.min()), float(arr.max())
        price_range = price_max - price_min if price_max != price_min else 1.0
        normalized = (arr - price_min) / price_range
        if self.model is None or len(series) < self.lookback:
            self.train(normalized)
        seq = list(normalized[-self.lookback:])
        preds_norm = []
        for _ in range(horizon):
            x = np.array(seq[-self.lookback:]).reshape(1, self.lookback, 1)
            p = float(np.clip(self.model.predict(x, verbose=0)[0, 0], 0, 1))
            preds_norm.append(p)
            seq.append(p)
        return [round(float(p * price_range + price_min), 4) for p in preds_norm]


model = PriceModel()

# ─────────────────────────────────────────────
#  Stock API routes (all @login_required)
# ─────────────────────────────────────────────

@app.route("/api/health")
def health():
    return jsonify({"status": "ok", "time": datetime.now(timezone.utc).isoformat(), "model_loaded": model.model is not None})


@app.route("/api/search")
@login_required
def search():
    q = (request.args.get("q") or "").strip().lower()
    if not q: return jsonify([])
    results = [s for s in POPULAR_STOCKS if q in s["symbol"].lower() or q in s["name"].lower() or (s.get("sector") and q in s["sector"].lower())]
    if not results and TICKER_RE.match(q):
        results = [{"symbol": q.upper(), "name": f"{q.upper()} (custom)", "sector": "Unknown"}]
    return jsonify(results[:30])


@app.route("/api/data")
@login_required
def data():
    ticker = request.args.get("ticker", "AAPL")
    n = int(request.args.get("n", 180))
    try:
        df = yf.Ticker(ticker).history(period=f"{n}d").reset_index()[["Date","Open","High","Low","Close","Volume"]]
        df.columns = ["date","open","high","low","close","volume"]
        df["date"] = df["date"].astype(str)
        return jsonify({"prices": df.to_dict("records"), "info": get_stock_info(ticker), "currency": get_currency(ticker)})
    except Exception as e:
        log.error("Data fetch error: %s", e)
        return jsonify({"error": str(e)}), 500


@app.route("/api/predict", methods=["POST"])
@login_required
def predict():
    data = request.get_json(silent=True) or {}
    ticker = data.get("ticker", "AAPL")
    horizon = int(data.get("horizon", DEFAULT_HORIZON))
    try:
        prices = yf.Ticker(ticker).history(period="1y")["Close"].values
        predictions = model.forecast(prices, horizon)
        return jsonify({"ticker": ticker, "horizon": horizon, "predictions": predictions, "last_price": float(prices[-1]) if len(prices) > 0 else 0})
    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500


@app.route("/api/news/<ticker>")
@login_required
def news(ticker):
    try:
        news_items = fetch_news(ticker)
        enriched = []
        titles = []
        for item in news_items:
            if isinstance(item, dict):
                title = item.get("title", "")
                tag, impact = headline_impact_tag(title)
                enriched.append({**item, "impact_tag": tag, "impact_score": impact})
                titles.append(title)
            else:
                title = str(item)
                tag, impact = headline_impact_tag(title)
                enriched.append({"title": title, "url": "", "source": "", "publishedAt": "", "impact_tag": tag, "impact_score": impact})
                titles.append(title)
        try: prices_arr = yf.Ticker(ticker).history(period="3mo")["Close"].values
        except: prices_arr = None
        sentiment = advanced_sentiment_score(titles, prices_array=prices_arr)
        return jsonify({"ticker": ticker, "news": enriched, "sentiment_score": sentiment,
                        "sentiment_label": get_sentiment_label(sentiment),
                        "fetched_at": datetime.now(timezone.utc).isoformat()})
    except Exception as e:
        log.error("News fetch error: %s", e)
        return jsonify({"error": str(e)}), 500


@app.route("/api/recommend", methods=["POST"])
@login_required
def recommend():
    data = request.get_json(silent=True) or {}
    ticker = data.get("ticker", "AAPL")
    horizon = int(data.get("horizon", DEFAULT_HORIZON))
    try:
        hist = yf.Ticker(ticker).history(period="1y")
        if len(hist) == 0: return jsonify({"error": "No price data available"}), 400
        prices = hist["Close"].values
        current_price = float(prices[-1])
        preds = model.forecast(prices, horizon)
        price_change = (preds[-1] - current_price) / current_price * 100

        delta = pd.Series(prices).diff()
        gain = delta.clip(lower=0).rolling(14).mean()
        loss = (-delta.clip(upper=0)).rolling(14).mean()
        rs = gain / loss.replace(0, np.nan)
        rsi = float(100 - (100 / (1 + rs.iloc[-1]))) if not np.isnan(rs.iloc[-1]) else 50.0

        ma20 = float(pd.Series(prices).rolling(20).mean().iloc[-1])
        ma50 = float(pd.Series(prices).rolling(50).mean().iloc[-1]) if len(prices) >= 50 else ma20
        ma_signal = (ma20 - ma50) / ma50 * 100
        momentum = (current_price - float(prices[-21])) / float(prices[-21]) * 100 if len(prices) > 21 else 0.0

        volumes = hist["Volume"].values
        vol_recent = float(volumes[-5:].mean()) if len(volumes) >= 5 else float(volumes.mean())
        vol_avg = float(volumes.mean()) if len(volumes) > 0 else 1.0
        vol_signal = (vol_recent - vol_avg) / vol_avg * 100

        news_items = fetch_news(ticker)
        titles = [item["title"] if isinstance(item, dict) else item for item in news_items]
        sentiment = advanced_sentiment_score(titles, prices_array=prices)

        rsi_score  = (50 - rsi) / 50 * 10
        ma_score   = max(-10, min(10, ma_signal))
        mom_score  = max(-10, min(10, momentum * 0.5))
        vol_score  = max(-5, min(5, vol_signal * 0.05))
        sent_score = sentiment * 20
        lstm_score = max(-15, min(15, price_change * 0.3))
        score = round(rsi_score + ma_score + mom_score + vol_score + sent_score + lstm_score, 2)

        if score > 12:   action = "Strong Buy"
        elif score > 4:  action = "Buy"
        elif score > -4: action = "Hold"
        elif score > -12:action = "Sell"
        else:            action = "Strong Sell"

        return jsonify({
            "action": action, "score": score,
            "predicted_return_pct": round(price_change, 2),
            "sentiment_score": sentiment, "sentiment_label": get_sentiment_label(sentiment),
            "predictions": preds, "current_price": round(current_price, 2),
            "target_price": round(float(preds[-1]), 2),
            "rsi": round(rsi, 1), "ma20": round(ma20, 2), "ma50": round(ma50, 2),
            "momentum_pct": round(momentum, 2), "news_sample": news_items[:3],
            "stock_info": get_stock_info(ticker), "currency": get_currency(ticker)
        })
    except Exception as e:
        traceback.print_exc()
        return jsonify({"error": str(e)}), 500


@app.route("/api/market-overview")
@login_required
def market_overview():
    try:
        indices = {"SPY":"S&P 500","QQQ":"NASDAQ 100","DIA":"Dow Jones","IWM":"Russell 2000","^NSEI":"Nifty 50","^BSESN":"Sensex"}
        overview = {}
        for symbol, name in indices.items():
            try:
                data = yf.Ticker(symbol).history(period="5d")
                if len(data) > 0:
                    current  = data["Close"].iloc[-1]
                    previous = data["Close"].iloc[-2] if len(data) > 1 else current
                    change   = ((current - previous) / previous) * 100
                    overview[symbol] = {"name": name, "price": round(current, 2), "change": round(change, 2),
                                        "isPositive": change >= 0, "currency": "INR" if symbol in ("^NSEI","^BSESN") else "USD"}
            except: continue
        return jsonify(overview)
    except Exception as e:
        log.error("Market overview error: %s", e)
        return jsonify({"error": str(e)}), 500

@app.route("/api/company/<ticker>")
@login_required
def company_name(ticker):
    ticker = (ticker or "").strip().upper()
    if not ticker or not TICKER_RE.match(ticker):
        return jsonify({"error": "Valid ticker required"}), 400
    name = None
    # Prefer POPULAR_STOCKS name when present
    for s in POPULAR_STOCKS:
        if s["symbol"].upper() == ticker:
            name = s.get("name")
            break
    if not name:
        name = get_company_display_name(ticker) or ticker
    return jsonify({"ticker": ticker, "name": name})

@app.route("/api/metrics/<ticker>")
@login_required
def metrics(ticker):
    """
    Key metrics (Tickertape-style) from yfinance.info.
    """
    ticker = (ticker or "").strip().upper()
    if not ticker or not TICKER_RE.match(ticker):
        return jsonify({"error": "Valid ticker required"}), 400
    try:
        info = yf.Ticker(ticker).info or {}
        # Some fields vary by asset / exchange; keep it defensive.
        out = {
            "ticker": ticker,
            "name": info.get("shortName") or info.get("longName") or get_company_display_name(ticker) or ticker,
            "exchange": info.get("exchange") or info.get("fullExchangeName") or info.get("market") or "",
            "currency": info.get("currency") or get_currency(ticker),
            "sector": info.get("sector") or "N/A",
            "industry": info.get("industry") or "N/A",
            "market_cap": info.get("marketCap"),
            "pe_ttm": info.get("trailingPE"),
            "pb": info.get("priceToBook"),
            "eps_ttm": info.get("trailingEps"),
            "peg": info.get("pegRatio"),
            "profit_margin": info.get("profitMargins"),  # fraction (0-1)
            "dividend_yield": info.get("dividendYield"),  # fraction (0-1)
            "beta": info.get("beta"),
            "high_52w": info.get("fiftyTwoWeekHigh"),
            "low_52w": info.get("fiftyTwoWeekLow"),
        }
        return jsonify(out)
    except Exception as e:
        log.warning("Metrics failed for %s: %s", ticker, e)
        return jsonify({"error": str(e)}), 500

@app.route("/api/financials/<ticker>")
@login_required
def financials(ticker):
    """
    Lightweight quarterly financials (revenue, net income) if available via yfinance.
    Output is intentionally simple for charts.
    """
    ticker = (ticker or "").strip().upper()
    if not ticker or not TICKER_RE.match(ticker):
        return jsonify({"error": "Valid ticker required"}), 400
    try:
        t = yf.Ticker(ticker)
        q = getattr(t, "quarterly_financials", None)
        if q is None or getattr(q, "empty", True):
            # Some tickers expose 'quarterly_income_stmt' in newer yfinance versions
            q = getattr(t, "quarterly_income_stmt", None)
        if q is None or getattr(q, "empty", True):
            return jsonify({"ticker": ticker, "periods": [], "revenue": [], "net_income": [], "note": "Financials not available"}), 200

        df = q.copy()
        # yfinance usually returns columns as periods; rows are line items.
        # Normalize common keys.
        def pick_row(candidates):
            for k in candidates:
                if k in df.index:
                    return df.loc[k]
            return None

        rev = pick_row(["Total Revenue", "TotalRevenue", "Revenue"])
        ni = pick_row(["Net Income", "NetIncome", "Net Income Applicable To Common Shares"])

        # periods as strings
        periods = [str(c)[:10] for c in list(df.columns)]
        revenue = [None] * len(periods)
        net_income = [None] * len(periods)
        if rev is not None:
            revenue = [None if pd.isna(v) else float(v) for v in list(rev.values)]
        if ni is not None:
            net_income = [None if pd.isna(v) else float(v) for v in list(ni.values)]

        return jsonify({
            "ticker": ticker,
            "periods": periods,
            "revenue": revenue,
            "net_income": net_income,
            "currency": get_currency(ticker),
        })
    except Exception as e:
        log.warning("Financials failed for %s: %s", ticker, e)
        return jsonify({"error": str(e)}), 500

@app.route("/api/insights/<ticker>")
@login_required
def insights(ticker):
    """
    Lightweight AIML-style insights (technical + risk) without external LLM dependency.
    """
    ticker = (ticker or "").strip().upper()
    if not ticker or not TICKER_RE.match(ticker):
        return jsonify({"error": "Valid ticker required"}), 400
    try:
        hist = yf.Ticker(ticker).history(period="1y")
        if hist is None or len(hist) < 60:
            return jsonify({"ticker": ticker, "insights": ["Not enough data for insights."], "as_of": datetime.now(timezone.utc).isoformat()})
        close = hist["Close"].astype(float).values
        vol = hist["Volume"].astype(float).values if "Volume" in hist else None

        s_close = pd.Series(close)
        r = s_close.pct_change().dropna()
        vol20 = float(r.tail(20).std() * np.sqrt(252)) if len(r) >= 20 else float(r.std() * np.sqrt(252))
        ma20 = float(s_close.rolling(20).mean().iloc[-1])
        ma50 = float(s_close.rolling(50).mean().iloc[-1])
        ma200 = float(s_close.rolling(200).mean().iloc[-1]) if len(s_close) >= 200 else None

        # RSI(14)
        delta = s_close.diff()
        gain = delta.clip(lower=0).rolling(14).mean()
        loss = (-delta.clip(upper=0)).rolling(14).mean()
        rs = gain / loss.replace(0, np.nan)
        rsi = float(100 - (100 / (1 + rs.iloc[-1]))) if not pd.isna(rs.iloc[-1]) else 50.0

        last = float(close[-1])
        trend = "Uptrend" if ma20 > ma50 else "Downtrend"
        regime = "Bullish" if (ma200 is not None and last > ma200) else ("Mixed" if ma200 is not None else "Mixed")

        # Support / resistance (simple)
        recent = s_close.tail(90)
        support = float(recent.quantile(0.15))
        resistance = float(recent.quantile(0.85))

        insights = []
        insights.append(f"Trend: {trend} (MA20 {ma20:.2f} vs MA50 {ma50:.2f}).")
        insights.append(f"Regime: {regime}.")
        insights.append(f"RSI(14): {rsi:.1f} ({'Overbought' if rsi>70 else 'Oversold' if rsi<30 else 'Neutral'}).")
        insights.append(f"90D support/resistance: ~{support:.2f} / ~{resistance:.2f}.")
        insights.append(f"Estimated annualized volatility: {vol20*100:.1f}%.")
        if vol is not None and len(vol) >= 30:
            v_recent = float(np.mean(vol[-5:]))
            v_avg = float(np.mean(vol[-30:]))
            if v_avg > 0:
                delta_v = (v_recent - v_avg) / v_avg * 100
                insights.append(f"Volume: last 5D vs 30D avg = {delta_v:+.1f}%.")

        name = get_company_display_name(ticker) or ticker
        return jsonify({"ticker": ticker, "name": name, "insights": insights, "as_of": datetime.now(timezone.utc).isoformat()})
    except Exception as e:
        log.warning("Insights failed for %s: %s", ticker, e)
        return jsonify({"error": str(e)}), 500

@app.route("/api/stream")
def stream():
    """
    Server-Sent Events stream:
    - price_alert: when an alert triggers
    - daily_summary: when cached summary changes
    Requires authenticated session cookie (Flask-Login).
    """
    if not current_user.is_authenticated:
        return jsonify({"error": "Unauthorized"}), 401

    user_id = int(current_user.id)

    def sse_pack(event: str, data_obj: dict):
        return f"event: {event}\n" + f"data: {json.dumps(data_obj, ensure_ascii=False)}\n\n"

    def gen():
        last_summary_seen = _last_summary_at
        yield sse_pack("hello", {"time": datetime.now(timezone.utc).isoformat()})

        while True:
            try:
                # 1) alert triggers (re-uses same logic as /api/alerts/check)
                with app.app_context():
                    active = PriceAlert.query.filter_by(user_id=user_id, is_active=True).all()
                    triggered = []
                    for a in active:
                        last = get_latest_close(a.stock_symbol)
                        if last is None:
                            continue
                        hit = (last >= float(a.target_price)) if a.direction == "above" else (last <= float(a.target_price))
                        if hit:
                            a.is_active = False
                            a.triggered_at = datetime.utcnow()
                            triggered.append({
                                "id": a.id,
                                "symbol": a.stock_symbol,
                                "target_price": float(a.target_price),
                                "direction": a.direction,
                                "last_price": float(last),
                                "currency": get_currency(a.stock_symbol),
                                "triggered_at": a.triggered_at.isoformat(),
                            })
                    if triggered:
                        db.session.commit()
                        yield sse_pack("price_alert", {"triggered": triggered})

                # 2) daily summary update signal (cached)
                with _summary_lock:
                    current_as_of = _last_summary_at
                    payload = _last_summary
                if payload and current_as_of and current_as_of != last_summary_seen:
                    last_summary_seen = current_as_of
                    yield sse_pack("daily_summary", payload)

                # 3) heartbeat
                yield "event: ping\ndata: {}\n\n"
                time.sleep(25)
            except GeneratorExit:
                return
            except Exception:
                # keep stream alive on intermittent errors
                time.sleep(10)

    return Response(gen(), mimetype="text/event-stream", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

# ─────────────────────────────────────────────
#  Portfolio (paper trading)
# ─────────────────────────────────────────────

@app.route("/api/portfolio", methods=["GET"])
@login_required
def get_portfolio():
    items = Portfolio.query.filter_by(user_id=current_user.id).order_by(Portfolio.bought_at.desc()).all()
    results = []
    for it in items:
        last = get_latest_close(it.stock_symbol)
        pnl = None if last is None else (last - float(it.buy_price)) * float(it.quantity)
        pnl_pct = None if last is None else ((last - float(it.buy_price)) / float(it.buy_price) * 100) if float(it.buy_price) else None
        results.append({
            "id": it.id,
            "symbol": it.stock_symbol,
            "buy_price": float(it.buy_price),
            "quantity": float(it.quantity),
            "bought_at": it.bought_at.isoformat() if it.bought_at else None,
            "last_price": last,
            "pnl": None if pnl is None else round(float(pnl), 2),
            "pnl_pct": None if pnl_pct is None else round(float(pnl_pct), 2),
            "currency": get_currency(it.stock_symbol),
        })
    return jsonify(results)


@app.route("/api/portfolio", methods=["POST"])
@login_required
def add_portfolio():
    data = request.get_json(silent=True) or {}
    symbol = (data.get("symbol") or "").strip().upper()
    buy_price = data.get("buy_price")
    quantity = data.get("quantity")
    if not symbol or not TICKER_RE.match(symbol):
        return jsonify({"error": "Valid symbol required"}), 400
    try:
        buy_price = float(buy_price)
        quantity = float(quantity)
    except Exception:
        return jsonify({"error": "buy_price and quantity must be numbers"}), 400
    if buy_price <= 0 or quantity <= 0:
        return jsonify({"error": "buy_price and quantity must be > 0"}), 400
    it = Portfolio(user_id=current_user.id, stock_symbol=symbol, buy_price=buy_price, quantity=quantity)
    db.session.add(it)
    db.session.commit()
    return jsonify({"id": it.id, "symbol": symbol}), 201


@app.route("/api/portfolio/<int:item_id>", methods=["DELETE"])
@login_required
def delete_portfolio(item_id):
    it = Portfolio.query.filter_by(id=item_id, user_id=current_user.id).first()
    if not it:
        return jsonify({"error": "Not found"}), 404
    db.session.delete(it)
    db.session.commit()
    return jsonify({"deleted": True})


# ─────────────────────────────────────────────
#  Price alerts (browser notifications via polling)
# ─────────────────────────────────────────────

@app.route("/api/alerts", methods=["GET"])
@login_required
def get_alerts():
    items = PriceAlert.query.filter_by(user_id=current_user.id).order_by(PriceAlert.created_at.desc()).all()
    return jsonify([{
        "id": a.id,
        "symbol": a.stock_symbol,
        "target_price": float(a.target_price),
        "direction": a.direction,
        "is_active": bool(a.is_active),
        "created_at": a.created_at.isoformat() if a.created_at else None,
        "triggered_at": a.triggered_at.isoformat() if a.triggered_at else None,
        "currency": get_currency(a.stock_symbol),
    } for a in items])


@app.route("/api/alerts", methods=["POST"])
@login_required
def add_alert():
    data = request.get_json(silent=True) or {}
    symbol = (data.get("symbol") or "").strip().upper()
    direction = (data.get("direction") or "above").strip().lower()
    target_price = data.get("target_price")
    if not symbol or not TICKER_RE.match(symbol):
        return jsonify({"error": "Valid symbol required"}), 400
    if direction not in ("above", "below"):
        return jsonify({"error": "direction must be above|below"}), 400
    try:
        target_price = float(target_price)
    except Exception:
        return jsonify({"error": "target_price must be a number"}), 400
    if target_price <= 0:
        return jsonify({"error": "target_price must be > 0"}), 400
    a = PriceAlert(user_id=current_user.id, stock_symbol=symbol, target_price=target_price, direction=direction, is_active=True)
    db.session.add(a)
    db.session.commit()
    return jsonify({"id": a.id}), 201


@app.route("/api/alerts/<int:alert_id>", methods=["DELETE"])
@login_required
def delete_alert(alert_id):
    a = PriceAlert.query.filter_by(id=alert_id, user_id=current_user.id).first()
    if not a:
        return jsonify({"error": "Not found"}), 404
    db.session.delete(a)
    db.session.commit()
    return jsonify({"deleted": True})


@app.route("/api/alerts/check", methods=["POST"])
@login_required
def check_alerts():
    """Client polls this endpoint; we mark triggered alerts server-side."""
    active = PriceAlert.query.filter_by(user_id=current_user.id, is_active=True).all()
    triggered = []
    for a in active:
        last = get_latest_close(a.stock_symbol)
        if last is None:
            continue
        hit = (last >= float(a.target_price)) if a.direction == "above" else (last <= float(a.target_price))
        if hit:
            a.is_active = False
            a.triggered_at = datetime.utcnow()
            triggered.append({
                "id": a.id,
                "symbol": a.stock_symbol,
                "target_price": float(a.target_price),
                "direction": a.direction,
                "last_price": last,
                "currency": get_currency(a.stock_symbol),
                "triggered_at": a.triggered_at.isoformat(),
            })
    if triggered:
        db.session.commit()
    return jsonify({"triggered": triggered})


# ─────────────────────────────────────────────
#  Daily market summary (top gainers/losers)
# ─────────────────────────────────────────────

@app.route("/api/daily-summary")
@login_required
def daily_summary():
    # Prefer cached, otherwise compute on-demand
    with _summary_lock:
        cached = _last_summary
    if cached:
        return jsonify(cached)
    return jsonify(refresh_daily_summary_cache())

@app.route("/api/daily-summary/run", methods=["POST"])
@login_required
def daily_summary_run():
    payload = refresh_daily_summary_cache()
    return jsonify(payload)


# ─────────────────────────────────────────────
#  PDF report export
# ─────────────────────────────────────────────

@app.route("/api/report/<ticker>")
@login_required
def report_pdf(ticker):
    ticker = (ticker or "").strip().upper()
    if not ticker or not TICKER_RE.match(ticker):
        return jsonify({"error": "Valid ticker required"}), 400
    try:
        from reportlab.lib.pagesizes import letter
        from reportlab.pdfgen import canvas
    except Exception:
        return jsonify({"error": "PDF feature requires reportlab. Please pip install reportlab"}), 500

    # Lightweight report: fetch price + prediction + news
    hist = yf.Ticker(ticker).history(period="6mo")
    prices = hist["Close"].values if hist is not None and len(hist) else []
    last_price = float(prices[-1]) if len(prices) else None
    preds = model.forecast(prices, 7) if len(prices) else []
    news_items = fetch_news(ticker)
    titles = [item["title"] if isinstance(item, dict) else str(item) for item in news_items]
    sent = advanced_sentiment_score(titles, prices_array=prices if len(prices) else None)

    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=letter)
    w, h = letter
    y = h - 50
    c.setFont("Helvetica-Bold", 16)
    c.drawString(50, y, f"SmartInvest Analysis Report: {ticker}")
    y -= 24
    c.setFont("Helvetica", 10)
    c.drawString(50, y, f"Generated: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}")
    y -= 18
    c.drawString(50, y, f"Last price: {last_price if last_price is not None else 'N/A'} ({get_currency(ticker)})")
    y -= 18
    c.drawString(50, y, f"7-day AI forecast (end): {preds[-1] if preds else 'N/A'}")
    y -= 18
    c.drawString(50, y, f"News sentiment: {get_sentiment_label(sent)} ({sent})")
    y -= 26
    c.setFont("Helvetica-Bold", 12)
    c.drawString(50, y, "Recent headlines")
    y -= 16
    c.setFont("Helvetica", 10)
    for t in titles[:8]:
        if y < 60:
            c.showPage()
            y = h - 50
            c.setFont("Helvetica", 10)
        c.drawString(60, y, f"- {t[:110]}")
        y -= 14

    c.showPage()
    c.save()
    buf.seek(0)
    return send_file(buf, mimetype="application/pdf", as_attachment=True, download_name=f"{ticker}_report.pdf")

# ─────────────────────────────────────────────
#  Root redirect
# ─────────────────────────────────────────────
@app.route("/")
def index():
    return redirect(url_for('main.dashboard'))


# ─────────────────────────────────────────────
#  Run
# ─────────────────────────────────────────────
if __name__ == "__main__":
    import os
    port = int(os.environ.get('PORT', 8000))
    app.run(host='0.0.0.0', port=port, debug=False)