"""Group-aware fault classification, severity regression and noise stress test."""
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import classification_report, confusion_matrix, f1_score, mean_absolute_error
from sklearn.model_selection import train_test_split
from .features import engineer_features, feature_columns


def split_by_run(frame: pd.DataFrame, seed: int = 42):
    labels = frame.groupby("run_id")["fault_type"].agg(lambda s: s.mode().iloc[0])
    train_ids, test_ids = train_test_split(
        labels.index.to_numpy(), test_size=0.25, random_state=seed, stratify=labels.to_numpy()
    )
    return frame[frame.run_id.isin(train_ids)].copy(), frame[frame.run_id.isin(test_ids)].copy()


def fit_experiment(frame: pd.DataFrame, seed: int = 42) -> dict:
    x = engineer_features(frame)
    train, test = split_by_run(x, seed=seed)
    cols = feature_columns(x)
    classifier = RandomForestClassifier(
        n_estimators=400, min_samples_leaf=2, class_weight="balanced_subsample",
        random_state=seed, n_jobs=-1
    )
    classifier.fit(train[cols], train["fault_type"])
    pred = classifier.predict(test[cols])
    labels = sorted(x.fault_type.unique())
    report = classification_report(test.fault_type, pred, labels=labels, output_dict=True, zero_division=0)

    faulty_train = train[train.severity.gt(0)]
    faulty_test = test[test.severity.gt(0)]
    severity_model = RandomForestRegressor(
        n_estimators=250, min_samples_leaf=2, random_state=seed, n_jobs=-1
    )
    severity_model.fit(faulty_train[cols], faulty_train["severity"])
    severity_pred = severity_model.predict(faulty_test[cols])

    rng = np.random.default_rng(seed)
    scales = train[cols].std().replace(0, 1).fillna(1).to_numpy()
    noisy_test = test[cols].to_numpy() + rng.normal(0, 0.03, size=(len(test), len(cols))) * scales
    noisy_pred = classifier.predict(noisy_test)
    return {
        "classifier": classifier, "severity_model": severity_model, "feature_names": cols,
        "macro_f1": float(f1_score(test.fault_type, pred, average="macro")),
        "noise_macro_f1": float(f1_score(test.fault_type, noisy_pred, average="macro")),
        "severity_mae": float(mean_absolute_error(faulty_test.severity, severity_pred)),
        "classification_report": report,
        "confusion_matrix": confusion_matrix(test.fault_type, pred, labels=labels).tolist(),
        "labels": labels,
        "feature_importance": sorted(
            zip(cols, classifier.feature_importances_.tolist()), key=lambda item: item[1], reverse=True
        ),
        "predictions": pd.DataFrame({
            "run_id": test.run_id.to_numpy(), "actual_fault": test.fault_type.to_numpy(),
            "predicted_fault": pred, "actual_severity": test.severity.to_numpy()
        }),
        "train_run_count": int(train.run_id.nunique()),
        "test_run_count": int(test.run_id.nunique())
    }
