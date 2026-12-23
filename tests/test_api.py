import pytest
from fastapi.testclient import TestClient

from api import app

client = TestClient(app)


def test_health():
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


@pytest.mark.parametrize("question", ["", "a", "ab", "a" * 501])
def test_invalid_question(question):
    response = client.post("/ask", json={"question": question})

    assert response.status_code == 422


def test_missing_question():
    response = client.post("/ask", json={})

    assert response.status_code == 422
