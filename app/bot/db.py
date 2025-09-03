import os
import sqlite3
from datetime import date

DB_PATH = os.getenv("DB_PATH", "/data/bot.db")

DDL = """
CREATE TABLE IF NOT EXISTS users(
  user_id INTEGER PRIMARY KEY,
  username TEXT,
  is_admin INTEGER DEFAULT 0,
  is_premium INTEGER DEFAULT 0,
  daily_count INTEGER DEFAULT 0,
  last_reset TEXT
);
"""

def get_conn():
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute(DDL)
    return conn

_conn = get_conn()

def upsert_user(user_id: int, username: str):
    cur = _conn.cursor()
    cur.execute("SELECT user_id FROM users WHERE user_id=?", (user_id,))
    if cur.fetchone() is None:
        cur.execute("INSERT INTO users(user_id, username, last_reset, daily_count) VALUES(?,?,?,0)", (user_id, username, date.today().isoformat()))
    else:
        cur.execute("UPDATE users SET username=? WHERE user_id=?", (username, user_id))
    _conn.commit()

def get_user(user_id: int):
    cur = _conn.cursor()
    cur.execute("SELECT user_id, username, is_admin, is_premium, daily_count, last_reset FROM users WHERE user_id=?", (user_id,))
    row = cur.fetchone()
    return row

def set_admin(user_id: int, is_admin: int):
    _conn.execute("UPDATE users SET is_admin=? WHERE user_id=?", (1 if is_admin else 0, user_id))
    _conn.commit()

def set_premium(user_id: int, is_premium: int):
    _conn.execute("UPDATE users SET is_premium=? WHERE user_id=?", (1 if is_premium else 0, user_id))
    _conn.commit()

def inc_daily(user_id: int):
    today = date.today().isoformat()
    row = get_user(user_id)
    if row:
        _,_,_,_, cnt, last = row
        if last != today:
            _conn.execute("UPDATE users SET daily_count=?, last_reset=? WHERE user_id=?", (1, today, user_id))
            _conn.commit()
            return 1
        else:
            cnt = (cnt or 0) + 1
            _conn.execute("UPDATE users SET daily_count=? WHERE user_id=?", (cnt, user_id))
            _conn.commit()
            return cnt
    return 0

def reset_if_new_day(user_id: int):
    today = date.today().isoformat()
    row = get_user(user_id)
    if not row:
        return
    _,_,_,_, cnt, last = row
    if last != today:
        _conn.execute("UPDATE users SET daily_count=?, last_reset=? WHERE user_id=?", (0, today, user_id))
        _conn.commit()

def stats():
    cur = _conn.cursor()
    cur.execute("SELECT COUNT(1), SUM(is_premium), SUM(is_admin) FROM users")
    total, premium, admins = cur.fetchone()
    return total or 0, premium or 0, admins or 0

def find_user_by_username(username: str):
    u = username.lstrip('@')
    cur = _conn.cursor()
    cur.execute("SELECT user_id FROM users WHERE username=?", (u,))
    row = cur.fetchone()
    if row:
        return int(row[0])
    return None
