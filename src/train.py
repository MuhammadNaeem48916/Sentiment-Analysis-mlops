# src/train.py
"""
Sentiment Analysis Training Script
Full MLOps stack: Git + DVC + MLflow + Docker ready
"""

import os
import sys
import json
import pickle
import subprocess
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)
import mlflow
import mlflow.sklearn

from prepare import load_and_prepare


# ─────────────────────────────────────────────────
# Git helpers
# ─────────────────────────────────────────────────

def get_git_info():
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"]
        ).decode().strip()
        branch = subprocess.check_output(
            ["git", "rev-parse", "--abbrev-ref", "HEAD"]
        ).decode().strip()
    except Exception:
        commit, branch = "unknown", "unknown"
    return commit, branch


# ─────────────────────────────────────────────────
# Model definitions
# ─────────────────────────────────────────────────

def get_pipeline(model_type, params):
    """
    Each model is a Pipeline:
    TF-IDF Vectorizer → Classifier

    Why Pipeline?
    1. Vectorizer is fitted on train data only — no data leakage
    2. Both steps saved together as one artifact
    3. Prediction is one call: pipeline.predict(["raw text"])
    """

    # TF-IDF params
    tfidf_params = {
        "max_features": params.get("max_features", 5000),
        "ngram_range":  (1, params.get("ngram_max", 2)),
        "min_df":       params.get("min_df", 1),
        "sublinear_tf": True   # log normalization — standard for text
    }
    tfidf = TfidfVectorizer(**tfidf_params)

    if model_type == "logistic":
        from sklearn.linear_model import LogisticRegression
        clf = LogisticRegression(
            C=params.get("C", 1.0),
            max_iter=params.get("max_iter", 1000),
            multi_class="multinomial",
            random_state=42
        )

    elif model_type == "random_forest":
        from sklearn.ensemble import RandomForestClassifier
        clf = RandomForestClassifier(
            n_estimators=params.get("n_estimators", 100),
            max_depth=params.get("max_depth", None),
            random_state=42
        )

    elif model_type == "svm":
        from sklearn.svm import LinearSVC
        # LinearSVC is faster than SVC for text classification
        clf = LinearSVC(
            C=params.get("C", 1.0),
            max_iter=params.get("max_iter", 2000),
            random_state=42
        )

    elif model_type == "naive_bayes":
        from sklearn.naive_bayes import MultinomialNB
        # MultinomialNB is a classic for text classification
        # Works on raw TF-IDF counts — simple but effective
        tfidf = TfidfVectorizer(
            max_features=params.get("max_features", 5000),
            ngram_range=(1, params.get("ngram_max", 2)),
            min_df=params.get("min_df", 1)
            # no sublinear_tf — MultinomialNB needs non-negative values
        )
        clf = MultinomialNB(
            alpha=params.get("alpha", 1.0)
        )

    else:
        raise ValueError(f"Unknown model: {model_type}")

    return Pipeline([
        ("tfidf", tfidf),
        ("classifier", clf)
    ])


# ─────────────────────────────────────────────────
# Artifact generation
# ─────────────────────────────────────────────────

def save_confusion_matrix(y_test, preds, labels, path):
    fig, ax = plt.subplots(figsize=(7, 6))
    cm = confusion_matrix(y_test, preds, labels=labels)
    sns.heatmap(
        cm, annot=True, fmt="d",
        xticklabels=labels, yticklabels=labels,
        cmap="Blues", ax=ax
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Confusion Matrix — Sentiment Analysis")
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close()
    print(f"Confusion matrix saved → {path}")


def save_class_f1_chart(report_dict, path):
    """Bar chart of F1 score per sentiment class."""
    classes = ["negative", "neutral", "positive"]
    f1s = [report_dict[c]["f1-score"] for c in classes]
    colors = ["#e74c3c", "#95a5a6", "#2ecc71"]

    fig, ax = plt.subplots(figsize=(7, 5))
    bars = ax.bar(classes, f1s, color=colors, width=0.5)
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("F1 Score")
    ax.set_title("F1 Score per Sentiment Class")
    for bar, val in zip(bars, f1s):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.02,
            f"{val:.3f}",
            ha="center", fontsize=11
        )
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close()
    print(f"F1 chart saved → {path}")


# ─────────────────────────────────────────────────
# Main training function
# ─────────────────────────────────────────────────

def train(model_type="logistic", params=None):
    if params is None:
        params = {}

    DATA_PATH = "data/raw/reviews.csv"

    # --- load and prepare ---
    X_train, X_test, y_train, y_test = load_and_prepare(DATA_PATH)

    # --- git state ---
    git_commit, git_branch = get_git_info()

    # --- MLflow ---
    mlflow.set_experiment("sentiment-analysis")

    with mlflow.start_run(run_name=f"{model_type}_run"):

        # ── Tags ──────────────────────────────────────
        mlflow.set_tag("developer", "naeem")
        mlflow.set_tag("model_type", model_type)
        mlflow.set_tag("git_commit", git_commit)
        mlflow.set_tag("git_branch", git_branch)
        mlflow.set_tag("dataset", "amazon_reviews_v1")
        mlflow.set_tag("task", "sentiment_classification")
        mlflow.set_tag("classes", "positive,negative,neutral")

        # ── Parameters ────────────────────────────────
        all_params = {"model_type": model_type, **params}
        mlflow.log_params(all_params)

        # ── Train ─────────────────────────────────────
        pipeline = get_pipeline(model_type, params)
        pipeline.fit(X_train, y_train)
        preds = pipeline.predict(X_test)

        # ── Metrics ───────────────────────────────────
        accuracy    = accuracy_score(y_test, preds)
        f1_macro    = f1_score(y_test, preds, average="macro")
        f1_weighted = f1_score(y_test, preds, average="weighted")

        # per-class report
        labels      = ["negative", "neutral", "positive"]
        report_dict = classification_report(
            y_test, preds,
            labels=labels,
            output_dict=True
        )

        # per-class F1
        f1_negative = report_dict["negative"]["f1-score"]
        f1_neutral  = report_dict["neutral"]["f1-score"]
        f1_positive = report_dict["positive"]["f1-score"]

        mlflow.log_metrics({
            "accuracy":      round(accuracy, 4),
            "f1_macro":      round(f1_macro, 4),
            "f1_weighted":   round(f1_weighted, 4),
            "f1_negative":   round(f1_negative, 4),
            "f1_neutral":    round(f1_neutral, 4),
            "f1_positive":   round(f1_positive, 4),
            "train_size":    len(X_train),
            "test_size":     len(X_test)
        })

        # ── Print report ──────────────────────────────
        print("\n" + "=" * 55)
        print(f"  Experiment  : sentiment-analysis")
        print(f"  Model       : {model_type}")
        print(f"  Params      : {params}")
        print("-" * 55)
        print(f"  Accuracy    : {accuracy:.4f}")
        print(f"  F1 Macro    : {f1_macro:.4f}  ← primary metric")
        print(f"  F1 Weighted : {f1_weighted:.4f}")
        print("-" * 55)
        print(f"  F1 Negative : {f1_negative:.4f}")
        print(f"  F1 Neutral  : {f1_neutral:.4f}")
        print(f"  F1 Positive : {f1_positive:.4f}")
        print("=" * 55)
        print(classification_report(y_test, preds, labels=labels))

        # ── Artifacts ─────────────────────────────────
        os.makedirs("outputs", exist_ok=True)

        cm_path = f"outputs/confusion_matrix_{model_type}.png"
        f1_path = f"outputs/f1_per_class_{model_type}.png"

        save_confusion_matrix(y_test, preds, labels, cm_path)
        save_class_f1_chart(report_dict, f1_path)

        mlflow.log_artifact(cm_path)
        mlflow.log_artifact(f1_path)

        # ── Metrics JSON ──────────────────────────────
        metrics_data = {
            "model_type":   model_type,
            "params":       params,
            "accuracy":     round(accuracy, 4),
            "f1_macro":     round(f1_macro, 4),
            "f1_weighted":  round(f1_weighted, 4),
            "f1_negative":  round(f1_negative, 4),
            "f1_neutral":   round(f1_neutral, 4),
            "f1_positive":  round(f1_positive, 4)
        }
        os.makedirs("metrics", exist_ok=True)
        with open("metrics/scores.json", "w") as f:
            json.dump(metrics_data, f, indent=2)
        mlflow.log_artifact("metrics/scores.json")

        # ── Log model ─────────────────────────────────
        # the entire pipeline (tfidf + classifier) saved as one artifact
        # this means prediction needs only raw text — no separate preprocessing
        mlflow.sklearn.log_model(
            sk_model=pipeline,
            artifact_path="model",
            registered_model_name=f"sentiment-{model_type}"
        )

        # ── Save model locally for DVC ─────────────────
        os.makedirs("models", exist_ok=True)
        with open("models/model.pkl", "wb") as f:
            pickle.dump(pipeline, f)

        print(f"\nMLflow run logged ✓")
        print(f"Git commit  : {git_commit[:8]}")
        print(f"Git branch  : {git_branch}")

    return metrics_data


# ─────────────────────────────────────────────────
if __name__ == "__main__":
    model_type = sys.argv[1] if len(sys.argv) > 1 else "logistic"

    params = {}
    for arg in sys.argv[2:]:
        if "=" in arg:
            k, v = arg.split("=", 1)
            try:
                v = int(v)
            except ValueError:
                try:
                    v = float(v)
                except ValueError:
                    pass
            params[k] = v

    train(model_type, params)