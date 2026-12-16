# Build from the repo root: docker build -f app/Dockerfile -t cryon .
FROM node:22-slim AS web
WORKDIR /web
COPY app/frontend/package*.json ./
RUN npm ci
COPY app/frontend ./
RUN npm run build

FROM python:3.12-slim
WORKDIR /srv
COPY app/requirements.txt app/requirements.txt
RUN pip install --no-cache-dir -r app/requirements.txt
COPY app/__init__.py app/__init__.py
COPY app/backend app/backend
COPY --from=web /web/dist app/frontend/dist
ENV PORT=8000
EXPOSE 8000
CMD ["sh", "-c", "uvicorn app.backend.main:app --host 0.0.0.0 --port ${PORT}"]
