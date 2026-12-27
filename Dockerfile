FROM node:22-alpine AS frontend
WORKDIR /ui
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

FROM python:3.12-slim AS runtime
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    libglib2.0-0 \
    libgl1 \
    openssh-client \
    rsync \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
# Gigabytes of packages in a layer of their own, so a code change does not build and pull them again
RUN uv sync --frozen --no-dev --extra ml --no-install-project
COPY cleanflix/ ./cleanflix/
COPY --from=frontend /ui/dist ./frontend/dist
COPY docker-entrypoint.sh /usr/local/bin/docker-entrypoint.sh
RUN chmod +x /usr/local/bin/docker-entrypoint.sh

RUN uv sync --frozen --no-dev --extra ml

ENV CLEANFLIX_DATA_DIR=/data
ENV CLEANFLIX_WORK_DIR=/scratch
ENV HF_HOME=/data/cache/hf
ENV XDG_CACHE_HOME=/data/cache/xdg
ENV HOME=/data/cache/home
EXPOSE 8095

ENTRYPOINT ["/usr/local/bin/docker-entrypoint.sh"]
CMD ["uv", "run", "--no-sync", "cleanflix", "serve", "--host", "0.0.0.0", "--port", "8095"]
