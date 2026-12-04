FROM python:3.11-slim AS build

WORKDIR /build
COPY requirements.txt .
RUN pip install --no-cache-dir --prefix=/install -r requirements.txt

FROM python:3.11-slim

COPY --from=build /install /usr/local
WORKDIR /app

ENV HF_HOME="/app/.cache/huggingface"

COPY export_model.py .
COPY app/ ./app/

RUN python export_model.py && \
    python -c "from transformers import RobertaTokenizer; RobertaTokenizer.from_pretrained('roberta-base')"

RUN useradd --create-home appuser && chown -R appuser:appuser /app
USER appuser

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "2"]
