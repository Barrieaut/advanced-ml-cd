import os
import time
from concurrent.futures import ThreadPoolExecutor
import httpx
import numpy as np

BASE = os.getenv("API_URL", "http://localhost:8000")

def test_health_readiness():
    r = httpx.get(f"{BASE}/health", timeout=5.0)
    assert r.status_code == 200
    assert r.json()["status"] == "ok"

def test_standard_predictions():
    for text in ["I love this product!", "I hate it."]:
        r = httpx.post(f"{BASE}/predict", json={"text": text}, timeout=10.0)
        assert r.status_code == 200
        data = r.json()
        assert "label" in data
        assert data["label"] in ["positive", "negative"]

def test_unicode_emoji_and_negation():
    samples = [
        "This update is okay, nothing special.",
        "Great work! 🚀🔥💯",
        "Trés bien! 素晴らしいテスト",
        "I do not dislike this feature at all."
    ]
    for text in samples:
        r = httpx.post(f"{BASE}/predict", json={"text": text}, timeout=10.0)
        assert r.status_code == 200
        assert "label" in r.json()

def test_invalid_inputs_return_422():
    invalid_payloads = [
        {"text": ""},
        {"text": "    "},
        {},
        {"text": 12345},
        {"text": None},
        {"text": "a" * 2005}
    ]
    for payload in invalid_payloads:
        r = httpx.post(f"{BASE}/predict", json=payload, timeout=5.0)
        assert r.status_code == 422

def test_malicious_strings_handled_safely():
    payloads = [
        "'; DROP TABLE users; --",
        "<script>alert('xss')</script>"
    ]
    for text in payloads:
        r = httpx.post(f"{BASE}/predict", json={"text": text}, timeout=10.0)
        assert r.status_code == 200
        assert "label" in r.json()

def test_concurrent_load_and_p95_latency():
    num_requests = 50

    def worker(idx):
        start = time.perf_counter()
        resp = httpx.post(
            f"{BASE}/predict",
            json={"text": f"Concurrent benchmark request {idx}: fast and reliable."},
            timeout=30.0
        )
        latency_ms = (time.perf_counter() - start) * 1000.0
        return resp.status_code, latency_ms

    with ThreadPoolExecutor(max_workers=10) as pool:
        results = list(pool.map(worker, range(num_requests)))

    codes = [res[0] for res in results]
    latencies = [res[1] for res in results]

    error_rate = sum(1 for c in codes if c != 200) / num_requests
    p95_ms = float(np.percentile(latencies, 95))
    avg_ms = float(np.mean(latencies))

    print(f"\nBenchmark ({num_requests} reqs) -> Error rate: {error_rate:.2%}, Avg: {avg_ms:.1f}ms, p95: {p95_ms:.1f}ms")

    assert error_rate == 0.0
    assert p95_ms < 5000.0
