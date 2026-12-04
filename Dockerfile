# API image: serves the released model. Build after running the pipeline,
# because the model file is produced by training and is not stored in git.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PREDICTION_LOG=/app/logs/predictions.jsonl

WORKDIR /app

# Runtime dependencies only, at the exact versions pinned in requirements.txt,
# so the model is loaded with the library versions it was trained with.
COPY pyproject.toml README.md requirements.txt ./
COPY src ./src
RUN pip install --no-cache-dir -c requirements.txt .

COPY params.yaml ./
COPY models/model.joblib models/metadata.json ./models/

# Run as an unprivileged user.
RUN useradd --create-home appuser && mkdir -p /app/logs && chown -R appuser /app
USER appuser

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"

CMD ["uvicorn", "fakenews.serving.api:app", "--host", "0.0.0.0", "--port", "8000"]
