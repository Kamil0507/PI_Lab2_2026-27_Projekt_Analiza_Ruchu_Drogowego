# Obraz aplikacji: frontend (React/Vite) budowany w pierwszym etapie, backend FastAPI + YOLO26 (CPU) w drugim.
#   docker compose up --build      →  http://localhost:8000

# --- 1. frontend ---
FROM node:24-slim AS frontend
WORKDIR /src
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY frontend/ ./
RUN npm run build

# --- 2. backend ---
FROM python:3.13-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    YOLO_CONFIG_DIR=/tmp/ultralytics
# biblioteki systemowe wymagane przez OpenCV
RUN apt-get update \
 && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
 && rm -rf /var/lib/apt/lists/*
WORKDIR /app
# PyTorch w wersji CPU (bez CUDA: obraz ~1.5 GB zamiast ~6 GB)
RUN pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt ./
RUN pip install -r requirements.txt
# wagi YOLO26 pobierane przy budowaniu (oficjalne wydanie Ultralytics) – kontener działa bez internetu do modeli
RUN python -c "from ultralytics import YOLO; YOLO('yolo26n.pt'); YOLO('yolo26s.pt')"
COPY traffic/ traffic/
COPY backend/ backend/
COPY tools/ tools/
# wersje ONNX (~2x szybsza analiza na CPU); detektor wybiera je automatycznie
RUN python tools/export_onnx.py yolo26n.pt yolo26s.pt
COPY config/ config/
COPY --from=frontend /src/dist frontend/dist
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s CMD \
  python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/cameras', timeout=4)"
CMD ["python", "-m", "uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "8000"]
