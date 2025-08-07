from fastapi.testclient import TestClient
from app import app
import os

# Set up environment variables for testing
os.environ["API_TOKEN"] = "test-token"

client = TestClient(app)

def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["model_loaded"] is True

def test_predict():
    headers = {"x-api-token": "test-token"}
    data = {"texts": ["This is great!", "Terrible experience."]}
    response = client.post("/predict", json=data, headers=headers)
    assert response.status_code == 200
    assert "results" in response.json()
    assert len(response.json()["results"]) == 2
