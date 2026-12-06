"""Synthetic credit-risk baseline; not employer data."""
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, average_precision_score

def main():
    X, y = make_classification(n_samples=2000, n_features=10,
                               weights=[0.9, 0.1], random_state=42)
    Xtr, Xte, ytr, yte = train_test_split(X, y, stratify=y, random_state=42)
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    model.fit(Xtr, ytr)
    p = model.predict_proba(Xte)[:, 1]
    print({"ROC_AUC": roc_auc_score(yte, p),
           "PR_AUC": average_precision_score(yte, p)})

if __name__ == "__main__":
    main()
