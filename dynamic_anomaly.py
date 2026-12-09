
import os
import time
import warnings

import numpy as np
import pandas as pd
import shap

from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

INPUT_FILE = os.path.join(BASE_DIR, "dynamic_features.csv")
BASELINE_FILE = os.path.join(BASE_DIR, "baseline_dataset.csv")
OUTPUT_FILE = os.path.join(BASE_DIR, "dynamic_anomaly_results.csv")
SHAP_FILE = os.path.join(BASE_DIR, "shap_explanations.csv")
SHAP_SUMMARY_FILE = os.path.join(BASE_DIR, "shap_feature_importance.csv")

FEATURES = [
    "memory_used_percent",
    "process_count",
    "high_cpu_processes",
    "network_connection_count",
    "app_pss_kb",
    "app_rss_kb",
    "app_cpu_percent",
]

RANDOM_STATE = 42
N_ESTIMATORS = 100
SHAP_BACKGROUND_SIZE = 20
SHAP_NSAMPLES = 40


def load_data(path, description):
    if not os.path.isfile(path):
        raise FileNotFoundError(f"{description} file not found: {path}")

    data = pd.read_csv(path)

    if data.empty:
        raise ValueError(f"{description} dataset is empty")

    missing = [feature for feature in FEATURES if feature not in data.columns]
    if missing:
        raise ValueError(f"{description} is missing features: {missing}")

    for feature in FEATURES:
        data[feature] = pd.to_numeric(data[feature], errors="coerce")

    data[FEATURES] = data[FEATURES].replace(
        [np.inf, -np.inf], np.nan
    )

    data = data.loc[data[FEATURES].notna().any(axis=1)].copy()

    if data.empty:
        raise ValueError(f"{description} has no usable numeric observations")

    return data


def main():
    started = time.perf_counter()

    print("\n" + "=" * 60)
    print("TraceIQ - Dynamic Anomaly Analysis")
    print("=" * 60)

    try:
        baseline = load_data(BASELINE_FILE, "Baseline")
        target = load_data(INPUT_FILE, "Target")
    except Exception as error:
        print(f"ERROR: {error}")
        return

    # Retain the seven established features for dashboard compatibility.
    features = [
        feature for feature in FEATURES
        if baseline[feature].notna().any()
    ]

    baseline_X = baseline[features].copy()
    target_X = target[features].copy()

    # Remove target rows that have no usable measurements.
    usable_target = target_X.notna().any(axis=1)
    target = target.loc[usable_target].copy()
    target_X = target_X.loc[usable_target].copy()

    if target_X.empty:
        print("ERROR: No usable target samples.")
        return

    # Exclude baseline rows with no usable feature measurements.
    usable_baseline = baseline_X.notna().any(axis=1)
    baseline = baseline.loc[usable_baseline].copy()
    baseline_X = baseline_X.loc[usable_baseline].copy()

    if baseline_X.empty:
        print("ERROR: No usable baseline samples.")
        return

    print(f"Baseline rows: {len(baseline_X)}")
    print(f"Distinct baseline packages: {baseline['baseline_package'].nunique() if 'baseline_package' in baseline.columns else 'unknown'}")
    print(f"Target rows: {len(target_X)}")
    print(f"Features: {len(features)}")

    model = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        IsolationForest(
            n_estimators=N_ESTIMATORS,
            contamination="auto",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
    )

    try:
        model.fit(baseline_X)
        target["anomaly_label"] = model.predict(target_X)
        target["anomaly_score"] = model.decision_function(target_X)
    except Exception as error:
        print(f"ERROR during model analysis: {error}")
        return

    # Prototype heuristic, not a calibrated malware probability.
    target["dynamic_risk_score"] = (
        (1 - target["anomaly_score"]) * 50
    ).clip(0, 100)

    target["model_baseline_rows"] = len(baseline_X)
    target["model_baseline_packages"] = (
        baseline["baseline_package"].nunique()
        if "baseline_package" in baseline.columns else np.nan
    )

    print("\nGenerating SHAP explanations...")
    background_size = min(SHAP_BACKGROUND_SIZE, len(baseline_X))

    try:
        # Select one row per package first, then fill remaining background slots.
        selected_indices = []

        if "baseline_package" in baseline.columns:
            for _, group in baseline.groupby("baseline_package", sort=True):
                if len(selected_indices) >= background_size:
                    break
                selected_indices.append(
                    group.sample(n=1, random_state=RANDOM_STATE).index[0]
                )

        if len(selected_indices) < background_size:
            candidates = baseline_X.drop(
                index=selected_indices, errors="ignore"
            )
            remaining = background_size - len(selected_indices)

            if not candidates.empty:
                extra = candidates.sample(
                    n=min(remaining, len(candidates)),
                    random_state=RANDOM_STATE,
                )
                selected_indices.extend(extra.index.tolist())

        if selected_indices:
            background = baseline_X.loc[selected_indices].copy()
        else:
            background = baseline_X.sample(
                n=background_size, random_state=RANDOM_STATE
            )

        def predict_decision(values):
            frame = pd.DataFrame(values, columns=features)
            return model.decision_function(frame)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            explainer = shap.KernelExplainer(
                predict_decision,
                background.to_numpy(),
            )
            shap_values = explainer.shap_values(
                target_X.to_numpy(),
                nsamples=SHAP_NSAMPLES,
                silent=True,
            )

        shap_values = np.asarray(shap_values)

        if shap_values.ndim == 3 and shap_values.shape[-1] == 1:
            shap_values = shap_values[:, :, 0]

        expected_shape = (len(target_X), len(features))
        if shap_values.shape != expected_shape:
            raise ValueError(
                f"Unexpected SHAP shape {shap_values.shape}; expected {expected_shape}"
            )

        expected_value = float(
            np.asarray(explainer.expected_value).reshape(-1)[0]
        )

        for index, feature in enumerate(features):
            target[f"shap_{feature}"] = shap_values[:, index]

        target["shap_expected_value"] = expected_value
        target["shap_explained_output"] = "isolation_forest_decision_score"

        importance = pd.DataFrame({
            "feature": features,
            "mean_absolute_shap_value": np.mean(np.abs(shap_values), axis=0),
            "mean_shap_value": np.mean(shap_values, axis=0),
        }).sort_values("mean_absolute_shap_value", ascending=False)

        importance.to_csv(SHAP_SUMMARY_FILE, index=False)

        explanation_rows = []

        for row_index in range(len(target)):
            for feature_index, feature in enumerate(features):
                explanation_rows.append({
                    "timestamp": target.iloc[row_index].get("timestamp", ""),
                    "package_name": target.iloc[row_index].get("package_name", ""),
                    "anomaly_label": target.iloc[row_index]["anomaly_label"],
                    "anomaly_score": target.iloc[row_index]["anomaly_score"],
                    "dynamic_risk_score": target.iloc[row_index]["dynamic_risk_score"],
                    "feature": feature,
                    "feature_value": target_X.iloc[row_index, feature_index],
                    "shap_value": shap_values[row_index, feature_index],
                    "shap_expected_value": expected_value,
                    "explained_output": "isolation_forest_decision_score",
                })

        pd.DataFrame(explanation_rows).to_csv(SHAP_FILE, index=False)

        print("SHAP completed.")
        print("\nFeature importance:")
        print(importance.to_string(index=False))

    except Exception as error:
        for output_file in (SHAP_FILE, SHAP_SUMMARY_FILE):
            try:
                if os.path.exists(output_file):
                    os.remove(output_file)
            except OSError:
                pass

        print(f"WARNING: SHAP generation failed: {error}")
        print("Anomaly results will still be saved.")

    target.to_csv(OUTPUT_FILE, index=False)

    print("\nAnalysis completed.")
    print(f"Baseline rows used: {len(baseline_X)}")
    print(f"Target samples analyzed: {len(target)}")
    print(f"Results saved: {OUTPUT_FILE}")
    print("Labels: 1 = not identified as anomalous; -1 = identified as anomalous.")
    print("SHAP explains model decision scores, not malware probability.")
    print(f"Total time: {time.perf_counter() - started:.1f} seconds")


if __name__ == "__main__":
    main()
