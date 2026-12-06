from fastapi import FastAPI
from pydantic import BaseModel, Field
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

app = FastAPI(title="Synthetic Credit Risk API")
X, y = make_classification(n_samples=2000, n_features=10, weights=[0.9, 0.1], random_state=42)
model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(X, y)

class Request(BaseModel):
    features: list[float] = Field(min_length=10, max_length=10, description="Ten synthetic features; not real customer attributes")

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/predict")
def predict(request: Request):
    return {"synthetic_class_probability": float(model.predict_proba([request.features])[0, 1]), "demo_only": True}
