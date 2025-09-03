
FROM python:3.11-slim

ENV PIP_NO_CACHE_DIR=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    git build-essential && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt ./requirements.txt

# Устанавливаем torch (CPU) и затем остальные пакеты
RUN pip install --upgrade pip && \
    pip install --index-url https://download.pytorch.org/whl/cpu torch==2.3.1+cpu && \
    pip install -r requirements.txt

COPY app ./app

# Директория для БД
VOLUME ["/data"]

ENV MODEL_NAME="intfloat/multilingual-e5-base" \
    DEVICE="cpu" \
    EMBED_BATCH_SIZE="64" \
    WORD_CACHE_MAX="20000" \
    PHRASE_CACHE_MAX="20000" \
    WORKERS="1" \
    BOT_TOKEN="" \
    DAILY_LIMIT="10" \
    ADMINS="" \
    DB_PATH="/data/bot.db" \
    TEMPLATES_PATH="app/bot/templates/messages.ru.yaml"

CMD ["python", "-m", "app.bot.main"]
