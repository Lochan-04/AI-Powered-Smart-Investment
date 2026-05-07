# 📈 Smart Investment Assistant — with Auth & Personalization

A Flask-based Stock Market Prediction System with full **User Authentication** and **Personalised Watchlists**.

---

## 🚀 Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. (One-time) download TextBlob corpora
```bash
python -m textblob.download_corpora
```

### 3. Run the app
```bash
python app.py
```

Open **http://localhost:8000** — you'll land on the **Login** page.

---

## 🗂 Project Structure

```
stock_market/
├── app.py                  ← Main Flask application (all stock APIs + auth wiring)
├── models.py               ← SQLAlchemy ORM models (User, Watchlist, Portfolio)
├── requirements.txt
├── lstm_model.h5           ← Pre-trained LSTM weights
│
├── routes/
│   ├── __init__.py
│   ├── auth.py             ← /register  /login  /logout
│   └── main.py             ← /dashboard  /api/watchlist (CRUD)
│
└── templates/
    ├── login.html           ← Glassmorphism dark login page
    ├── register.html        ← Register with password-strength meter
    └── dashboard.html       ← Full dark-mode dashboard with sidebar + watchlist
```

---

## 🔒 Auth & Security

| Feature | Detail |
|---------|--------|
| Password hashing | `werkzeug.security.generate_password_hash` (PBKDF2-SHA256) |
| Session management | Flask-Login with persistent sessions (`remember_me`) |
| Route protection | `@login_required` on all stock APIs + dashboard |
| Redirect | Unauthenticated users → `/login` |

---

## 🗄 Database Tables

| Table | Columns |
|-------|---------|
| `users` | id, username, email, password_hash, created_at |
| `watchlist` | id, user_id (FK), stock_symbol, added_at |
| `portfolio` | id, user_id (FK), stock_symbol, buy_price, quantity, bought_at |

SQLite by default (`smartinvest.db`). Switch to MySQL/PostgreSQL by setting `DATABASE_URL` env var:
```bash
export DATABASE_URL="mysql+pymysql://user:pass@localhost/smartinvest"
```

---

## 🌍 Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `SECRET_KEY` | `dev-secret-…` | Flask secret — **change in production** |
| `DATABASE_URL` | `sqlite:///smartinvest.db` | Database connection string |
| `NEWSAPI_KEY` | — | Optional NewsAPI key for richer news |
| `ALPHA_VANTAGE_KEY` | — | Optional Alpha Vantage key |

---

## ✨ Features

- 🔐 Register / Login / Logout with secure password hashing
- ⭐ Personal watchlist (add/remove per-user, persisted in DB)
- 📊 AI-powered LSTM stock price forecasting
- 📰 Real-time news sentiment analysis
- 🌐 Market overview (S&P 500, NASDAQ, Nifty 50, Sensex…)
- 💱 USD ↔ INR live currency converter
- 🎤 Voice search
- 🌙 Beautiful dark-mode UI with live ticker strip
