# Advanced ML Continuous Delivery (`advanced-ml-cd`)

Containerized sentiment analysis inference service built with FastAPI and ONNX Runtime (`roberta-base`), featuring automated CI/CD testing via GitHub Actions and Kubernetes auto-scaling manifests.

## Architecture Overview
- **Model Export (`export_model.py`):** Exports pre-trained `roberta-base` sequence classification weights to ONNX (`opset 14`) with dynamic batch and sequence length axes.
- **Inference API (`app/main.py`):** FastAPI service loading `RobertaTokenizer` and `onnxruntime.InferenceSession` once at startup via lifespan events, enforcing input validation (`1` to `2000` characters), and serving predictions across 2 Uvicorn workers.
- **Containerization (`Dockerfile`):** Multi-stage build using `python:3.11-slim`, pre-caching model artifacts at build time, and executing as a non-root user (`appuser`).
- **Automated Testing (`tests/test_app.py`):** Pytest suite validating readiness (`/health`), standard predictions, Unicode/emoji/negation edge cases, invalid/oversized payload rejection (`HTTP 422`), malicious string safety, and 50-request concurrent stress benchmarks.
- **CI/CD & Scaling (`.github/workflows/ci-cd.yml`, `infra/`):** Automated Docker build and test execution on every push to `main`, plus Kubernetes Deployment and Horizontal Pod Autoscaler (HPA) manifests.

## Prerequisites
- Docker Desktop (or Docker Engine 24+)
- Python 3.11+ (for running local `pytest` suites)

## Running Locally with Docker
1. Build the container image:
   ```bash
   docker build -t advanced-ml-cd .
   ```
2. Start the container:
   ```bash
   docker run -d --name ml -p 8000:8000 advanced-ml-cd
   ```
3. Verify service health:
   ```bash
   curl http://localhost:8000/health
   ```
4. Send a prediction request:
   ```bash
   curl -X POST http://localhost:8000/predict \
     -H "Content-Type: application/json" \
     -d '{"text": "Continuous delivery makes ML deployments reliable!"}'
   ```

## Running Automated Tests & Benchmarks
With the container running on port `8000`:
```bash
pip install httpx pytest numpy
python -m pytest -v -s tests/test_app.py
```
Latest local benchmark (50 concurrent requests across 10 workers): `0.00%` error rate, `1014.2 ms` average latency, and `1135.9 ms` p95 latency.
