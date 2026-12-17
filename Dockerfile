FROM python:3.11-slim
RUN apt-get update && apt-get install -y ffmpeg && rm -rf /var/lib/apt/lists/*
WORKDIR /app
RUN pip install --no-cache-dir flask flask-cors
COPY . .
RUN mkdir -p uploads out
EXPOSE 8000
CMD ["python3", "app.py", "0.0.0.0:8000"]

