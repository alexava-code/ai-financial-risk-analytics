from fastapi.testclient import TestClient
from api.main import app
client = TestClient(app)

def test_health():
    assert client.get("/health").status_code == 200

def test_predict():
    r = client.post("/predict", json={"features": [0.0]*10})
    assert r.status_code == 200
    assert 0 <= r.json()["synthetic_class_probability"] <= 1

def test_invalid():
    assert client.post("/predict", json={"features": [0]}).status_code == 422
