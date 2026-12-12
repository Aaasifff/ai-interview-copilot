FROM python:3.11-slim

COPY --from=ghcr.io/astral-sh/uv:0.9 /uv /bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_NO_DEV=1 \
    PATH="/app/.venv/bin:$PATH" \
    DATA_DIR=/data HF_HOME=/models
WORKDIR /app

# Dependencies first, so that changing the code does not reinstall them.
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-install-project

COPY README.md ./
COPY src ./src
RUN uv sync --frozen --no-editable \
    && useradd --create-home app \
    && mkdir /data /models && chown app:app /data /models

USER app
EXPOSE 8501
CMD ["streamlit", "run", "src/interview_copilot/app.py", "--server.address=0.0.0.0", "--server.headless=true", "--browser.gatherUsageStats=false"]
