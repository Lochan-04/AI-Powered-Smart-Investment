"""
models.py – SQLAlchemy models for SmartInvest
Tables: users, watchlist, portfolio, price_alerts

HOW THE DATABASE FILE IS CREATED:
  - SQLite creates a file called  'smartinvest.db'  in your project folder
    the first time you call  db.create_all()  inside app.py.
  - If the file already exists, create_all() does nothing (safe to call every run).
  - To reset everything, just delete smartinvest.db and restart.
"""

from datetime import datetime
from flask_sqlalchemy import SQLAlchemy
from flask_login import UserMixin
from werkzeug.security import generate_password_hash, check_password_hash

# Single shared db instance — imported by app.py and every model
db = SQLAlchemy()


# ─────────────────────────────────────────────
#  User
# ─────────────────────────────────────────────
class User(UserMixin, db.Model):
    """One row = one registered account."""
    __tablename__ = "users"

    id            = db.Column(db.Integer,     primary_key=True)
    username      = db.Column(db.String(80),  nullable=False, unique=True)
    email         = db.Column(db.String(120), nullable=False, unique=True)
    password_hash = db.Column(db.String(256), nullable=False)
    created_at    = db.Column(db.DateTime,    default=datetime.utcnow)

    # Relationships — gives you user.watchlist, user.portfolio, user.alerts
    # cascade="all, delete-orphan" means deleting a User auto-deletes their rows too
    watchlist = db.relationship("Watchlist",  backref="user", lazy=True, cascade="all, delete-orphan")
    portfolio = db.relationship("Portfolio",  backref="user", lazy=True, cascade="all, delete-orphan")
    alerts    = db.relationship("PriceAlert", backref="user", lazy=True, cascade="all, delete-orphan")

    # ── password helpers ──────────────────────
    def set_password(self, raw_password: str) -> None:
        """Hash and store the password (never store plain text)."""
        self.password_hash = generate_password_hash(raw_password)

    def check_password(self, raw_password: str) -> bool:
        """Return True if raw_password matches the stored hash."""
        return check_password_hash(self.password_hash, raw_password)

    def __repr__(self) -> str:
        return f"<User {self.username!r}>"


# ─────────────────────────────────────────────
#  Watchlist
# ─────────────────────────────────────────────
class Watchlist(db.Model):
    """Stocks a user wants to keep an eye on.

    Used in templates:
        item.id           → remove button  (data-id="{{ item.id }}")
        item.stock_symbol → display ticker ({{ item.stock_symbol }})
    """
    __tablename__ = "watchlist"

    id           = db.Column(db.Integer,    primary_key=True)
    user_id      = db.Column(db.Integer,    db.ForeignKey("users.id"), nullable=False)
    stock_symbol = db.Column(db.String(20), nullable=False)
    added_at     = db.Column(db.DateTime,   default=datetime.utcnow)

    # A user cannot add the same ticker twice
    __table_args__ = (
        db.UniqueConstraint("user_id", "stock_symbol", name="uq_watchlist_user_symbol"),
    )

    def to_dict(self) -> dict:
        """Convert row to plain dict — useful for JSON API responses."""
        return {
            "id":           self.id,
            "stock_symbol": self.stock_symbol,
            "added_at":     self.added_at.isoformat() if self.added_at else None,
        }

    def __repr__(self) -> str:
        return f"<Watchlist user={self.user_id} symbol={self.stock_symbol!r}>"


# ─────────────────────────────────────────────
#  Portfolio  (paper trading)
# ─────────────────────────────────────────────
class Portfolio(db.Model):
    """One row = one paper-trade buy order.

    Used in app.py:
        it.stock_symbol  – ticker
        it.buy_price     – price paid per share  (Decimal)
        it.quantity      – number of shares       (Decimal)
        it.bought_at     – when the trade was recorded
    """
    __tablename__ = "portfolio"

    id           = db.Column(db.Integer,         primary_key=True)
    user_id      = db.Column(db.Integer,         db.ForeignKey("users.id"), nullable=False)
    stock_symbol = db.Column(db.String(20),      nullable=False)
    buy_price    = db.Column(db.Numeric(12, 4),  nullable=False)   # e.g. 1234.5678
    quantity     = db.Column(db.Numeric(12, 4),  nullable=False)   # e.g.   10.0000
    bought_at    = db.Column(db.DateTime,        default=datetime.utcnow)

    def to_dict(self) -> dict:
        return {
            "id":           self.id,
            "stock_symbol": self.stock_symbol,
            "buy_price":    float(self.buy_price),
            "quantity":     float(self.quantity),
            "bought_at":    self.bought_at.isoformat() if self.bought_at else None,
        }

    def __repr__(self) -> str:
        return f"<Portfolio user={self.user_id} {self.stock_symbol!r} qty={self.quantity}>"


# ─────────────────────────────────────────────
#  PriceAlert
# ─────────────────────────────────────────────
class PriceAlert(db.Model):
    """Trigger an alert when a stock crosses a price threshold.

    direction = "above"  → alert fires when price  > target_price
    direction = "below"  → alert fires when price  < target_price

    Used in app.py:
        a.stock_symbol   – ticker to watch
        a.target_price   – the threshold (Decimal)
        a.direction      – "above" or "below"
        a.is_active      – False once triggered (so it only fires once)
        a.triggered_at   – set when alert fires; None until then
    """
    __tablename__ = "price_alerts"

    id           = db.Column(db.Integer,        primary_key=True)
    user_id      = db.Column(db.Integer,        db.ForeignKey("users.id"), nullable=False)
    stock_symbol = db.Column(db.String(20),     nullable=False)
    target_price = db.Column(db.Numeric(12, 4), nullable=False)
    direction    = db.Column(db.String(10),     nullable=False, default="above")
    is_active    = db.Column(db.Boolean,        nullable=False, default=True)
    created_at   = db.Column(db.DateTime,       default=datetime.utcnow)
    triggered_at = db.Column(db.DateTime,       nullable=True)   # None until fired

    def to_dict(self) -> dict:
        return {
            "id":           self.id,
            "stock_symbol": self.stock_symbol,
            "target_price": float(self.target_price),
            "direction":    self.direction,
            "is_active":    bool(self.is_active),
            "created_at":   self.created_at.isoformat()   if self.created_at   else None,
            "triggered_at": self.triggered_at.isoformat() if self.triggered_at else None,
        }

    def __repr__(self) -> str:
        return f"<PriceAlert user={self.user_id} {self.stock_symbol!r} {self.direction} {self.target_price}>"