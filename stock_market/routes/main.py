from flask import Blueprint, render_template, jsonify, request
from flask_login import login_required, current_user
from models import db, Watchlist

main = Blueprint('main', __name__)


@main.route('/')
@login_required
def dashboard():
    watchlist = Watchlist.query.filter_by(user_id=current_user.id).all()
    return render_template('dashboard.html', user=current_user, watchlist=watchlist)


# ---- Watchlist API ----

@main.route('/api/watchlist', methods=['GET'])
@login_required
def get_watchlist():
    items = Watchlist.query.filter_by(user_id=current_user.id).all()
    return jsonify([{'id': w.id, 'symbol': w.stock_symbol} for w in items])


@main.route('/api/watchlist', methods=['POST'])
@login_required
def add_watchlist():
    data = request.get_json(silent=True) or {}
    symbol = (data.get('symbol') or '').strip().upper()
    if not symbol:
        return jsonify({'error': 'Symbol required'}), 400
    existing = Watchlist.query.filter_by(user_id=current_user.id, stock_symbol=symbol).first()
    if existing:
        return jsonify({'error': 'Already in watchlist'}), 409
    entry = Watchlist(user_id=current_user.id, stock_symbol=symbol)
    db.session.add(entry)
    db.session.commit()
    return jsonify({'id': entry.id, 'symbol': symbol}), 201


@main.route('/api/watchlist/<int:item_id>', methods=['DELETE'])
@login_required
def remove_watchlist(item_id):
    entry = Watchlist.query.filter_by(id=item_id, user_id=current_user.id).first()
    if not entry:
        return jsonify({'error': 'Not found'}), 404
    db.session.delete(entry)
    db.session.commit()
    return jsonify({'deleted': True})
