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
# Public models only, downloaded from the Hugging Face Hub and checked against
# config/models.sha256. After scripts/publish_models.py, set MODELS_REV to the commit sha it
# prints. Face models are never shipped to the hosted demo.
ARG MODELS_REPO=GarvItdby/trinetra-models
ARG MODELS_REV=1df2bd4aa9e16b177fed877c5fd8188285bd924a
COPY --chown=app scripts/fetch_models.py scripts/
RUN python scripts/fetch_models.py --repo "$MODELS_REPO" --rev "$MODELS_REV" && chown -R app models

USER app
EXPOSE 7860
HEALTHCHECK CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:7860/health')"
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "7860", "--workers", "1"]
