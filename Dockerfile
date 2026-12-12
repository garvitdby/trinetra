# Hugging Face Space (Docker SDK, free CPU basic). Serves the API on port 7860.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
RUN useradd -m -u 1000 app
WORKDIR /home/app/trinetra

COPY requirements.txt .
RUN pip install -r requirements.txt

COPY --chown=app trinetra/ trinetra/
COPY --chown=app api/ api/
COPY --chown=app config/ config/
# Public models only. Face models are never shipped to the hosted demo.
COPY --chown=app models/onnx/weapon_yolov5s.onnx models/onnx/fire_smoke_vgg16.onnx models/onnx/accident_cnn.onnx models/onnx/

USER app
EXPOSE 7860
HEALTHCHECK CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:7860/health')"
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "7860", "--workers", "1"]
