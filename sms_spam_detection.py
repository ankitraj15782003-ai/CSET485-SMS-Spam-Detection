"""CSET485: reproducible SMS spam detection experiment."""
from __future__ import annotations
import argparse, io, json, platform, urllib.request, zipfile
from pathlib import Path
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix, ConfusionMatrixDisplay)
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score, GridSearchCV
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

UCI_URL = "https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip"
RANDOM_STATE = 42

def load_dataset(local_path: str | None = None) -> pd.DataFrame:
    """Read the labelled UCI SMS corpus; local file is preferred for reproducibility."""
    if local_path:
        path = Path(local_path).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"Dataset file not found: {path}")
        raw = pd.read_csv(path, sep="\t", header=None, names=["label", "message"],
                          encoding="latin-1", quoting=3, on_bad_lines="skip")
    else:
        with urllib.request.urlopen(UCI_URL, timeout=60) as response:
            archive_bytes = response.read()
        with zipfile.ZipFile(io.BytesIO(archive_bytes)) as archive:
            member = next(n for n in archive.namelist() if n.endswith("SMSSpamCollection"))
            raw = pd.read_csv(archive.open(member), sep="\t", header=None,
                              names=["label", "message"], encoding="latin-1",
                              quoting=3, on_bad_lines="skip")
    raw = raw.dropna(subset=["label", "message"]).copy()
    raw["label"] = raw["label"].astype(str).str.strip().str.lower()
    raw["message"] = raw["message"].astype(str).str.strip()
    raw = raw[raw["label"].isin(["ham", "spam"]) & raw["message"].ne("")].reset_index(drop=True)
    raw["target"] = raw["label"].map({"ham": 0, "spam": 1}).astype(int)
    if raw.empty or raw["target"].nunique() != 2:
        raise ValueError("Dataset must contain non-empty ham and spam records.")
    return raw

def make_pipeline(classifier):
    return Pipeline([
        ("tfidf", TfidfVectorizer(lowercase=True, ngram_range=(1, 2),
                                  min_df=2, sublinear_tf=True)),
        ("classifier", classifier),
    ])

def main():
    parser = argparse.ArgumentParser(description="Train and evaluate SMS spam classifiers")
    parser.add_argument("--data", default=None, help="Path to extracted SMSSpamCollection file")
    parser.add_argument("--output-dir", default="outputs")
    args = parser.parse_args()
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    data = load_dataset(args.data)
    if len(data) != 5574:
        print(f"WARNING: expected 5,574 records in the original corpus; loaded {len(data)}")
    print(f"Validated records: {len(data)}")
    print("Class counts:\n", data["label"].value_counts().to_string())

    X_train, X_test, y_train, y_test = train_test_split(
        data["message"], data["target"], test_size=0.20,
        random_state=RANDOM_STATE, stratify=data["target"])

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    models = {
        "Multinomial Naive Bayes": make_pipeline(MultinomialNB(alpha=0.5)),
        "Logistic Regression": make_pipeline(LogisticRegression(
            max_iter=2000, class_weight="balanced", random_state=RANDOM_STATE)),
        "Linear SVM": make_pipeline(LinearSVC(
            class_weight="balanced", random_state=RANDOM_STATE)),
    }

    cv_rows = []
    for name, model in models.items():
        scores = cross_val_score(model, X_train, y_train, cv=cv, scoring="f1", n_jobs=-1)
        cv_rows.append({"Model": name, "CV F1 mean": scores.mean(), "CV F1 std": scores.std()})
    cv_results = pd.DataFrame(cv_rows).sort_values("CV F1 mean", ascending=False)
    cv_results.to_csv(out / "cross_validation_results.csv", index=False)

    test_rows, fitted, predictions = [], {}, {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        fitted[name], predictions[name] = model, pred
        test_rows.append({
            "Model": name,
            "Accuracy": accuracy_score(y_test, pred),
            "Precision": precision_score(y_test, pred, zero_division=0),
            "Recall": recall_score(y_test, pred, zero_division=0),
            "F1-score": f1_score(y_test, pred, zero_division=0),
        })
    test_results = pd.DataFrame(test_rows)
    test_results.to_csv(out / "model_comparison_results.csv", index=False)

    selected_name = str(cv_results.iloc[0]["Model"])
    selected_model = fitted[selected_name]
    selected_pred = predictions[selected_name]
    cm = confusion_matrix(y_test, selected_pred, labels=[0, 1])
    ConfusionMatrixDisplay(cm, display_labels=["Ham", "Spam"]).plot(values_format="d")
    plt.title(f"Confusion Matrix - {selected_name}")
    plt.tight_layout()
    plt.savefig(out / "confusion_matrix.png", dpi=220, bbox_inches="tight")
    plt.close()

    (out / "classification_report.txt").write_text(
        classification_report(y_test, selected_pred, target_names=["ham", "spam"], zero_division=0),
        encoding="utf-8")

    lr = make_pipeline(LogisticRegression(
        max_iter=2000, class_weight="balanced", random_state=RANDOM_STATE))
    grid = GridSearchCV(
        lr, {"classifier__C": [0.1, 1.0, 3.0, 10.0]},
        scoring="f1", cv=cv, n_jobs=-1, return_train_score=True)
    grid.fit(X_train, y_train)
    tuning = pd.DataFrame(grid.cv_results_)[
        ["param_classifier__C", "mean_test_score", "std_test_score"]
    ].rename(columns={
        "param_classifier__C": "C",
        "mean_test_score": "CV F1 mean",
        "std_test_score": "CV F1 std"})
    tuning.to_csv(out / "logistic_regression_tuning.csv", index=False)

    tuned_pred = grid.best_estimator_.predict(X_test)
    tuned_metrics = {
        "accuracy": accuracy_score(y_test, tuned_pred),
        "precision": precision_score(y_test, tuned_pred, zero_division=0),
        "recall": recall_score(y_test, tuned_pred, zero_division=0),
        "f1": f1_score(y_test, tuned_pred, zero_division=0),
    }
    joblib.dump({
        "model": selected_model, "model_name": selected_name,
        "labels": {0: "ham", 1: "spam"}
    }, out / "sms_spam_model.joblib")

    metadata = {
        "dataset_records": int(len(data)),
        "ham_records": int((data["target"] == 0).sum()),
        "spam_records": int((data["target"] == 1).sum()),
        "train_records": int(len(X_train)), "test_records": int(len(X_test)),
        "test_size": 0.20, "random_state": RANDOM_STATE,
        "selected_baseline": selected_name,
        "best_logistic_regression_C": float(grid.best_params_["classifier__C"]),
        "best_logistic_regression_cv_f1": float(grid.best_score_),
        "tuned_logistic_regression_test_metrics": tuned_metrics,
        "selected_model_confusion_matrix_labels": ["ham", "spam"],
        "selected_model_confusion_matrix": cm.tolist(),
        "python": platform.python_version(), "scikit_learn": sklearn.__version__,
        "pandas": pd.__version__, "numpy": np.__version__,
    }
    (out / "run_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print("\nHeld-out test results (spam is positive):")
    print(test_results.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("\nTraining-only cross-validation:")
    print(cv_results.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("\nBest Logistic Regression C:", metadata["best_logistic_regression_C"])
    print("Confusion matrix [ham, spam]:\n", cm)
    print("Outputs:", out.resolve())
    print("Demo predictions [spam-example, ham-example]:",
          selected_model.predict([
              "Congratulations! You won a free prize. Call now.",
              "Are we still meeting at 4 pm?"
          ]).tolist())

if __name__ == "__main__":
    main()
