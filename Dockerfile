FROM node:24-slim AS web
WORKDIR /web
COPY web/package*.json ./
RUN npm ci
COPY web/ ./
RUN npm run build

FROM python:3.12-slim
WORKDIR /srv
ENV HF_HOME=/opt/hf PYTHONUNBUFFERED=1 EMBED_THREADS=1
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt
COPY app/ app/
# Bake the model into the image so a cold start doesn't download it.
RUN python -c "from app.embedding import load; load()"
ENV HF_HUB_OFFLINE=1
COPY --from=web /web/dist web/dist
CMD ["sh", "-c", "exec uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
