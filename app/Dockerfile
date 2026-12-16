# This file packages the web interface as a separate Docker image. 
# Since the interface does not run the model itself but only communicates with it via the API, 
# the image is very small. It uses Python 3.12 and installs only the three packages required by the interface (streamlit, 
# requests, and pandas) using the versions listedrequirements.txt”. For security, it runs as an unauthenticated user. 
# The interface listens on port 8501. The image must be built from the project’s root directory.


FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -c requirements.txt streamlit requests pandas
COPY app/streamlit_app.py .

RUN useradd --create-home appuser
USER appuser

EXPOSE 8501
CMD ["streamlit", "run", "streamlit_app.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true"]