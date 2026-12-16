# This file packages the API as a Docker image. 
# This ensures that the API works the same way everywhere without requiring any additional installations on the computer. 
# It starts with Python 3.12 and installs only the packages required by the API using the versions specified in “requirements.txt”, 
# ensuring the model is loaded using the same versions used during training. 
# It then copies the code, configuration, and trained model into the image.
# Since the model file is not in Git, this image must be built after the pipeline runs and the model is generated. 
# For security, the API runs as an unauthenticated user. Docker checks every 30 seconds to see if the API is running.
# The API listens on port 8000.

FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PREDICTION_LOG=/app/logs/predictions.jsonl

WORKDIR /app

COPY pyproject.toml README.md requirements.txt ./
COPY src ./src
RUN pip install --no-cache-dir -c requirements.txt .

COPY params.yaml ./
COPY models/model.joblib models/metadata.json ./models/

RUN useradd --create-home appuser && mkdir -p /app/logs && chown -R appuser /app
USER appuser

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"

CMD ["uvicorn", "fakenews.serving.api:app", "--host", "0.0.0.0", "--port", "8000"]