FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    FLASK_ENV=production

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .
RUN python scripts/download_models.py

EXPOSE 10000
CMD ["sh", "-c", "gunicorn -w 1 --threads 2 --timeout 120 -b 0.0.0.0:${PORT:-10000} \"app:create_app('production')\""]
