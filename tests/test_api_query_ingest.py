from pathlib import Path

from fastapi.testclient import TestClient

from api.main import app
from shared.config import ROOT_DIR


client = TestClient(app)


def test_query_endpoint_round_trip():
    response = client.post("/query", json={"query": "What does Article 21 protect?", "top_k": 1})
    assert response.status_code == 200
    payload = response.json()
    assert "answer" in payload
    assert "correction_log" in payload
    assert payload["node_trace"][0]["retrieved_count"] == 1


def test_ingest_endpoint_from_url_validation():
    response = client.post("/ingest")
    assert response.status_code == 400


def test_ingest_endpoint_with_file():
    sample = ROOT_DIR / "data" / "corpus" / "article21_bail.txt"
    with sample.open("rb") as handle:
        response = client.post("/ingest", files={"file": ("article21_bail.txt", handle, "text/plain")})
    assert response.status_code == 200
    assert response.json()["chunks_indexed"] >= 1


def test_query_stream_endpoint():
    with client.stream("GET", "/query/stream?query=What%20does%20Article%2021%20protect%3F&top_k=1") as response:
        body = "".join(list(response.iter_text()))
    assert response.status_code == 200
    assert "event: node" in body
    assert "event: final" in body
