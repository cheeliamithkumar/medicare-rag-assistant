from fastapi.testclient import TestClient

from app import api
from tests.test_pipeline import pipeline


def test_ask_endpoint(monkeypatch):
    monkeypatch.setattr(api, "get_pipeline", lambda: pipeline("The penalty is 1% per month [S1]."))
    client = TestClient(api.app)
    response = client.post("/ask", json={"question": "How is the late enrollment penalty calculated?"})
    assert response.status_code == 200
    body = response.json()
    assert body["cited"] == [1] and body["sources"][0]["page"] == 1


def test_rejects_empty_question():
    assert TestClient(api.app).post("/ask", json={"question": ""}).status_code == 422
