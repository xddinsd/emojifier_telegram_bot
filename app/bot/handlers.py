
import os

import yaml
from aiogram import F, Router
from aiogram.filters import Command
from aiogram.types import Message

from app.emojifier import emojify_text

from . import db

DAILY_LIMIT = int(os.getenv("DAILY_LIMIT", "10"))
ADMINS_ENV = os.getenv("ADMINS", "")
ADMINS = set(int(x) for x in ADMINS_ENV.split(",") if x.strip().isdigit())

TEMPLATES_PATH = os.getenv("TEMPLATES_PATH", "app/bot/templates/messages.ru.yaml")
with open(TEMPLATES_PATH, "r", encoding="utf-8") as f:
    TPL = yaml.safe_load(f)

router = Router()

@router.message(Command("start"))
async def cmd_start(m: Message):
    db.upsert_user(m.from_user.id, m.from_user.username or "")
    if m.from_user.id in ADMINS:
        db.set_admin(m.from_user.id, 1)
    await m.answer(TPL["welcome"])

@router.message(Command("help"))
async def cmd_help(m: Message):
    await m.answer(TPL["help"])

@router.message(Command("remaining"))
async def cmd_remaining(m: Message):
    db.reset_if_new_day(m.from_user.id)
    row = db.get_user(m.from_user.id)
    if not row:
        await m.answer(TPL["error"])
        return
    _,_,_, is_premium, cnt, _ = row
    if is_premium:
        await m.answer(TPL["remaining_premium"])
    else:
        left = max(0, DAILY_LIMIT - (cnt or 0))
        await m.answer(TPL["remaining"].format(left=left, limit=DAILY_LIMIT))

@router.message(Command("admin"))
async def cmd_admin(m: Message):
    row = db.get_user(m.from_user.id)
    if not row or not row[2]:
        await m.answer(TPL["not_admin"])
        return
    await m.answer(TPL["admin_help"])

@router.message(Command("grant"))
async def cmd_grant(m: Message):
    row = db.get_user(m.from_user.id)
    if not row or not row[2]:
        await m.answer(TPL["not_admin"])
        return
    args = (m.text or "").split()
    if len(args) < 2:
        await m.answer("Usage: /grant <user_id|@username>")
        return
    target = args[1]
    uid = None
    if target.lstrip("-").isdigit():
        uid = int(target)
    else:
        uid = db.find_user_by_username(target)
    if not uid:
        await m.answer("Пользователь не найден.")
        return
    db.set_premium(uid, 1)
    await m.answer(TPL["premium_granted"].format(user=target))

@router.message(Command("revoke"))
async def cmd_revoke(m: Message):
    row = db.get_user(m.from_user.id)
    if not row or not row[2]:
        await m.answer(TPL["not_admin"])
        return
    args = (m.text or "").split()
    if len(args) < 2:
        await m.answer("Usage: /revoke <user_id|@username>")
        return
    target = args[1]
    uid = None
    if target.lstrip("-").isdigit():
        uid = int(target)
    else:
        uid = db.find_user_by_username(target)
    if not uid:
        await m.answer("Пользователь не найден.")
        return
    db.set_premium(uid, 0)
    await m.answer(TPL["premium_revoked"].format(user=target))

@router.message(Command("stats"))
async def cmd_stats(m: Message):
    row = db.get_user(m.from_user.id)
    if not row or not row[2]:
        await m.answer(TPL["not_admin"])
        return
    total, premium, admins = db.stats()
    await m.answer(f"Пользователей: {total}\nПремиум: {premium}\nАдминов: {admins}")

@router.message(F.text)
async def handle_text(m: Message):
    db.upsert_user(m.from_user.id, m.from_user.username or "")
    db.reset_if_new_day(m.from_user.id)
    row = db.get_user(m.from_user.id)
    is_premium = bool(row[3]) if row else False
    cnt = int(row[4]) if row else 0
    if not is_premium and cnt >= DAILY_LIMIT:
        await m.answer(TPL["limit_exceeded"].format(limit=DAILY_LIMIT))
        return
    try:
        text = m.text or ""
        if not text.strip():
            await m.answer(TPL["empty"])
            return
        out = emojify_text(text)
        db.inc_daily(m.from_user.id)
        await m.answer(out)
    except Exception:
        await m.answer(TPL["error"])
