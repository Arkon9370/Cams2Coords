FROM python:3.12-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 HF_HOME=/home/cam2coords/.cache/huggingface
RUN apt-get update && apt-get install -y --no-install-recommends git libglib2.0-0 libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && useradd --create-home --uid 1000 cam2coords \
    && install -d -o cam2coords -g cam2coords "$HF_HOME"
WORKDIR /app
COPY requirements.txt requirements-model.txt requirements-da3.txt ./
RUN python -m pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.8.0 torchvision==0.23.0 \
    && python -m pip install --no-cache-dir -r requirements-model.txt \
    && python -m pip install --no-cache-dir --no-deps -r requirements-da3.txt
COPY *.py ./
COPY assets/leaflet ./assets/leaflet
USER cam2coords
EXPOSE 7860
ENTRYPOINT ["python", "app.py", "--host", "0.0.0.0", "--port", "7860"]
