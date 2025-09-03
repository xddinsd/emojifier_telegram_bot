
import asyncio
import logging
import os

import uvloop
from aiogram import Bot, Dispatcher
from aiogram.client.default import DefaultBotProperties

from .handlers import router

logging.basicConfig(level=logging.INFO)

BOT_TOKEN = os.getenv("BOT_TOKEN", "")

async def main():
    dp = Dispatcher()
    dp.include_router(router)
    bot = Bot(token=BOT_TOKEN, default=DefaultBotProperties(parse_mode=None))
    await dp.start_polling(bot)

if __name__ == "__main__":
    uvloop.install()
    asyncio.run(main())
