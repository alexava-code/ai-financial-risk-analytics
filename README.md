# AI Financial Risk Analytics

Planned credit risk and financial analytics prototype using public or synthetic data. No model implemented yet.

## Status
Work in progress — initial repository scaffold.

## Structure
- `data/`
- `notebooks/`
- `src/`
- `tests/`
- `dashboard/`

## Setup
Proposed Python dependencies are listed in requirements.txt; versions and execution instructions remain to be validated.

## Responsible use
Use only authorized data and code. Do not commit confidential information or credentials.


## Runnable starter example

[examples/credit_risk.py](examples/credit_risk.py) — Synthetic classification baseline with leakage-aware preprocessing and held-out evaluation.

```sh
python examples/credit_risk.py
```

This is newly authored demonstration code, not recovered original coursework, thesis code, or production code. Execution has not yet been independently verified. Requires Python and scikit-learn; install with `pip install scikit-learn numpy`.


## API prototype

POST /predict with ten synthetic numeric features. Model trains on synthetic data at startup; not a calibrated real-world PD model.

```bash
pip install -r requirements-api.txt
python -m uvicorn api.main:app --reload
# Open http://127.0.0.1:8000/docs
python -m pytest tests
# Optional container:
docker build -t portfolio-api .
docker run --rm -p 127.0.0.1:8000:8000 portfolio-api
```

Prototype only. Tests and container build have not yet been executed. Do not expose publicly without security review.
