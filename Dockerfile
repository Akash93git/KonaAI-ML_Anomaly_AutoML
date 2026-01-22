# -----------------------------------
# 1. Builder Stage
# -----------------------------------
FROM python:3.12-slim-bookworm AS builder

# GitHub token for private repository access
ARG GITHUB_TOKEN
ENV GITHUB_TOKEN=${GITHUB_TOKEN}

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

# Install ODBC, pip, uv, and dependencies in a single layer
COPY pyproject.toml requirements.txt* ./
RUN set -eux; \
    apt-get update; \
    apt-get install -y --no-install-recommends \
        build-essential curl gnupg ca-certificates git \
        unixodbc unixodbc-dev libgomp1; \
    # Add Microsoft repo for msodbcsql18 (required for SQL Server ODBC)
    curl -fsSL https://packages.microsoft.com/keys/microsoft.asc | gpg --dearmor -o /etc/apt/trusted.gpg.d/microsoft.gpg; \
    echo "deb [arch=amd64,arm64,armhf signed-by=/etc/apt/trusted.gpg.d/microsoft.gpg] https://packages.microsoft.com/debian/12/prod bookworm main" \
      > /etc/apt/sources.list.d/mssql-release.list; \
    apt-get update; \
    apt-get install -y nano; \
    ACCEPT_EULA=Y apt-get install -y --no-install-recommends msodbcsql18; \
    pip install --upgrade pip; \
    pip install uv; \
    # Configure git to use token for GitHub authentication
    if [ -n "$GITHUB_TOKEN" ]; then \
        git config --global url."https://${GITHUB_TOKEN}@github.com/".insteadOf "https://github.com/"; \
    fi; \
    uv pip install --system --no-cache-dir .; \
    # Clean up git config to avoid leaking token
    git config --global --unset url."https://${GITHUB_TOKEN}@github.com/".insteadOf || true; \
    apt-get clean; \
    rm -rf /var/lib/apt/lists/*

# Copy the rest of the code
COPY . .

# --- Webserver image ---
FROM builder AS webserver
CMD ["python", "setup_service.py", "web"]

# --- Worker image ---
FROM builder AS worker
CMD ["python", "setup_service.py", "worker"]

# --- Scheduler Image ---
FROM builder AS scheduler
CMD ["python", "setup_service.py", "scheduler"]