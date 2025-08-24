"""Train an outlier detection model using AutoEncoder (PyOD).

Behavior:
- If a dataset is available at ./data/creditcard.csv it will be loaded.
- Otherwise a synthetic imbalanced dataset is generated.
- The script attempts to use PyOD's AutoEncoder (requires TensorFlow).
- If TensorFlow is not available, it falls back to IsolationForest to allow a quick smoke test.

Outputs:
- saves a PNG plot of reconstruction/error distribution at ./artifacts/error_hist.png
- prints a short report (ROC AUC / PR AUC when labels are available)

Usage: python src/train_autoencoder.py
"""
import os
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.model_selection import train_test_split

DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "creditcard.csv"
ARTIFACTS = Path(__file__).resolve().parents[1] / "artifacts"
ARTIFACTS.mkdir(parents=True, exist_ok=True)


def load_or_generate_data():
    """Load dataset if exists, otherwise generate synthetic data."""
    if DATA_PATH.exists():
        print(f"Loading dataset from {DATA_PATH}")
        df = pd.read_csv(DATA_PATH)
        # Kaggle creditcard.csv uses 'Class' column: 1 = fraud, 0 = normal
        if 'Class' in df.columns:
            X = df.drop(columns=['Class']).values
            y = df['Class'].values
        else:
            X = df.values
            y = None
    else:
        print("Dataset not found; generating synthetic dataset for a smoke test.")
        from sklearn.datasets import make_classification

        X, y = make_classification(
            n_samples=20000,
            n_features=30,
            n_informative=10,
            n_redundant=5,
            n_clusters_per_class=1,
            weights=[0.995, 0.005],
            flip_y=0,
            random_state=42,
        )
    return X, y


def try_train_autoencoder(X_train, X_test):
    """Attempt to train PyOD AutoEncoder; return scores and method used."""
    try:
        # Import inside function to allow fallback if tensorflow/torch missing
        from pyod.models.auto_encoder import AutoEncoder

        # pyod AutoEncoder signature may use 'epoch_num' instead of 'epochs'
        ae = AutoEncoder(epoch_num=30, batch_size=128, verbose=0)
        ae.fit(X_train)
        # PyOD returns decision_scores_ (higher = more abnormal)
        test_scores = ae.decision_function(X_test)
        return test_scores, 'AutoEncoder (PyOD)'
    except Exception as e:
        warnings.warn(f"AutoEncoder training failed ({e}); falling back to IsolationForest.")
        from sklearn.ensemble import IsolationForest

        iso = IsolationForest(random_state=42, contamination=0.005)
        iso.fit(X_train)
        # flip sign so that higher = more abnormal to keep consistency
        test_scores = -iso.decision_function(X_test)
        return test_scores, 'IsolationForest (fallback)'


def main():
    X, y = load_or_generate_data()

    # Standardize features
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)

    # Split; if labels exist, keep a test split that preserves class imbalance
    if y is not None:
        X_train, X_test, y_train, y_test = train_test_split(
            Xs, y, test_size=0.2, stratify=y, random_state=42
        )
    else:
        X_train, X_test = train_test_split(Xs, test_size=0.2, random_state=42)
        y_test = None

    # For AutoEncoder, we usually train on (mostly) normal data. If labels are available,
    # filter training set to normal examples only.
    if y is not None:
        X_train_norm = X_train[y_train == 0]
        if len(X_train_norm) < max(100, 0.5 * len(X_train)):
            # fallback: use full training set if not enough normal-only samples
            X_train_norm = X_train
    else:
        X_train_norm = X_train

    test_scores, method = try_train_autoencoder(X_train_norm, X_test)
    print(f"Method used: {method}")

    # Save histogram of scores
    plt.figure(figsize=(8, 5))
    plt.hist(test_scores, bins=80, color='C0', alpha=0.7)
    plt.title(f'Reconstruction/Error scores ({method})')
    plt.xlabel('Anomaly score (higher = more abnormal)')
    plt.ylabel('Count')
    out_path = ARTIFACTS / 'error_hist.png'
    plt.tight_layout()
    plt.savefig(out_path)
    print(f"Saved score histogram to {out_path}")

    # If labels available, compute evaluation metrics
    if y_test is not None:
        try:
            auc = roc_auc_score(y_test, test_scores)
            ap = average_precision_score(y_test, test_scores)
            print(f"ROC AUC: {auc:.4f}")
            print(f"PR AUC:  {ap:.4f}")
        except Exception as e:
            print(f"Could not compute metrics: {e}")


if __name__ == '__main__':
    main()
