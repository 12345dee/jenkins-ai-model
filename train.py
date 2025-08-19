import json, os, joblib
from pathlib import Path
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# Optional MLflow logging (works even if mlflow absent by skipping)
USE_MLFLOW = True
try:
    import mlflow
    mlflow.set_tracking_uri("file:./mlruns")
except Exception:
    USE_MLFLOW = False

X, y = load_iris(return_X_y=True, as_frame=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

clf = LogisticRegression(max_iter=200)
clf.fit(X_train, y_train)

pred = clf.predict(X_test)
acc = accuracy_score(y_test, pred)

# Save artifacts
art_dir = Path("artifacts")
art_dir.mkdir(exist_ok=True)
joblib.dump(clf, art_dir / "model.joblib")

metrics = {"accuracy": float(acc)}
(art_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))

print(f"Saved model to {art_dir/'model.joblib'}, accuracy={acc:.4f}")

if USE_MLFLOW:
    with mlflow.start_run():
        mlflow.log_param("model", "LogisticRegression")
        mlflow.log_metric("accuracy", acc)
        mlflow.sklearn.log_model(clf, "model")
