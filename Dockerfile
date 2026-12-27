FROM node:22-alpine AS frontend
WORKDIR /ui
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

# The package list without the release number, so a release does not count as new packages
FROM python:3.12-slim AS packages
COPY pyproject.toml uv.lock /app/
RUN sed -i '/^name = "cleanflix"$/{n;s/.*/version = "0"/}' /app/pyproject.toml /app/uv.lock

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
# Gigabytes of packages in a layer of their own, so a code change does not build and pull them again
COPY --from=packages /app/ ./
RUN uv sync --frozen --no-dev --extra ml --no-install-project
COPY pyproject.toml uv.lock README.md ./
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
