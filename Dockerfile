FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8000

WORKDIR /app

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY main.py api_server.py ./
COPY src ./src
COPY dataset ./dataset
COPY models ./models

# Rebuild model & metrics inside the container runtime so pickle matches installed scikit-learn
RUN python main.py

EXPOSE 8000

CMD ["python", "api_server.py"]
