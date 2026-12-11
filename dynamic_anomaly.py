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
EXPECTED_TARGET_SAMPLES = 10


def load_data(path, description, require_package=False):
    """Load a CSV and validate the seven established dynamic features."""
    if not os.path.isfile(path):
        raise FileNotFoundError(f"{description} file not found: {path}")

    data = pd.read_csv(path)

    if data.empty:
        raise ValueError(f"{description} dataset is empty")

    missing = [feature for feature in FEATURES if feature not in data.columns]
    if missing:
        raise ValueError(f"{description} is missing features: {missing}")

    if require_package and "package_name" not in data.columns:
        raise ValueError(
            f"{description} is missing the required 'package_name' column"
        )

    for feature in FEATURES:
        data[feature] = pd.to_numeric(data[feature], errors="coerce")

    data[FEATURES] = data[FEATURES].replace([np.inf, -np.inf], np.nan)

    # Retain rows with at least one measurable feature. The model pipeline
    # imputes individual missing feature values using baseline medians.
    usable_rows = data[FEATURES].notna().any(axis=1)
    removed_rows = int((~usable_rows).sum())
    data = data.loc[usable_rows].copy()

    if data.empty:
        raise ValueError(
            f"{description} has no usable numeric observations"
        )

    if require_package:
        data["package_name"] = data["package_name"].fillna("").astype(str).str.strip()
        data = data.loc[data["package_name"] != ""].copy()
        if data.empty:
            raise ValueError(
                f"{description} has no rows with a valid package_name"
            )

    if removed_rows:
        print(
            f"{description}: excluded {removed_rows} row(s) "
            "with no usable feature measurements."
        )

    return data


def remove_old_shap_outputs():
    """Avoid leaving SHAP files from a previous run if SHAP fails."""
    for output_file in (SHAP_FILE, SHAP_SUMMARY_FILE):
        try:
            if os.path.exists(output_file):
                os.remove(output_file)
        except OSError as error:
            print(f"WARNING: Could not remove old SHAP file {output_file}: {error}")


def main():
    started = time.perf_counter()

    print("\n" + "=" * 60)
    print("TraceIQ - Dynamic Anomaly Analysis")
    print("=" * 60)

    try:
        baseline = load_data(BASELINE_FILE, "Baseline")
        target = load_data(INPUT_FILE, "Target", require_package=True)
    except Exception as error:
        print(f"ERROR: {error}")
        return 1

    # Preserve the seven established feature names and dashboard compatibility.
    features = [
        feature for feature in FEATURES
        if baseline[feature].notna().any()
    ]

    if not features:
        print("ERROR: No baseline features contain usable numeric values.")
        return 1

    baseline_X = baseline[features].copy()
    target_X = target[features].copy()

    # Require one APK/package per target analysis.
    target_packages = sorted(target["package_name"].unique().tolist())
    if len(target_packages) != 1:
        print(
            "ERROR: Target data must contain exactly one package. "
            f"Found: {target_packages}"
        )
        return 1

    if len(target_X) != EXPECTED_TARGET_SAMPLES:
        print(
            f"ERROR: Expected {EXPECTED_TARGET_SAMPLES} target samples, "
            f"but found {len(target_X)}. Re-run runtime collection before "
            "anomaly analysis."
        )
        return 1

    package_name = target_packages[0]

    # Exclude baseline rows that contain no measurable feature values.
    usable_baseline = baseline_X.notna().any(axis=1)
    baseline = baseline.loc[usable_baseline].copy()
    baseline_X = baseline_X.loc[usable_baseline].copy()

    if baseline_X.empty:
        print("ERROR: Baseline has no usable observations.")
        return 1

    # Report missing measurements. Individual missing cells are imputed by
    # the median imputer fitted on the baseline data.
    baseline_missing = int(baseline_X.isna().sum().sum())
    target_missing = int(target_X.isna().sum().sum())
    target_cells = int(target_X.shape[0] * target_X.shape[1])

    print(f"Target package: {package_name}")
    print(f"Baseline rows used: {len(baseline_X)}")
    print(
        "Distinct baseline packages: "
        f"{baseline['baseline_package'].nunique() if 'baseline_package' in baseline.columns else 'unknown'}"
    )
    print(f"Target samples: {len(target_X)}")
    print(f"Features used: {len(features)}")
    print(
        f"Missing baseline feature values to impute: "
        f"{baseline_missing}"
    )
    print(
        f"Missing target feature values to impute: "
        f"{target_missing} of {target_cells}"
    )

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
        return 1

    # This is a prototype heuristic derived from the Isolation Forest
    # decision score. It is not a calibrated malware probability.
    target["dynamic_risk_score"] = (
        (1 - target["anomaly_score"]) * 50
    ).clip(0, 100)

    target["model_baseline_rows"] = len(baseline_X)
    target["model_baseline_packages"] = (
        baseline["baseline_package"].nunique()
        if "baseline_package" in baseline.columns else np.nan
    )
    target["target_missing_feature_values"] = target_missing
    target["target_feature_value_count"] = target_cells

    # SHAP is optional: anomaly results are still saved if explanation
    # generation is unavailable or fails.
    print("\nGenerating SHAP explanations...")
    background_size = min(SHAP_BACKGROUND_SIZE, len(baseline_X))

    try:
        selected_indices = []

        # Select one background observation per package where possible,
        # then fill remaining slots from the rest of the baseline.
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
                f"Unexpected SHAP shape {shap_values.shape}; "
                f"expected {expected_shape}"
            )

        expected_value = float(
            np.asarray(explainer.expected_value).reshape(-1)[0]
        )

        for index, feature in enumerate(features):
            target[f"shap_{feature}"] = shap_values[:, index]

        target["shap_expected_value"] = expected_value
        target["shap_explained_output"] = (
            "isolation_forest_decision_score"
        )

        importance = pd.DataFrame({
            "feature": features,
            "mean_absolute_shap_value": np.mean(
                np.abs(shap_values), axis=0
            ),
            "mean_shap_value": np.mean(shap_values, axis=0),
        }).sort_values(
            "mean_absolute_shap_value", ascending=False
        )

        importance.to_csv(SHAP_SUMMARY_FILE, index=False)

        explanation_rows = []
        for row_index in range(len(target)):
            for feature_index, feature in enumerate(features):
                explanation_rows.append({
                    "timestamp": target.iloc[row_index].get("timestamp", ""),
                    "package_name": target.iloc[row_index].get(
                        "package_name", ""
                    ),
                    "anomaly_label": target.iloc[row_index]["anomaly_label"],
                    "anomaly_score": target.iloc[row_index]["anomaly_score"],
                    "dynamic_risk_score": target.iloc[row_index][
                        "dynamic_risk_score"
                    ],
                    "feature": feature,
                    "feature_value": target_X.iloc[
                        row_index, feature_index
                    ],
                    "shap_value": shap_values[
                        row_index, feature_index
                    ],
                    "shap_expected_value": expected_value,
                    "explained_output": (
                        "isolation_forest_decision_score"
                    ),
                })

        pd.DataFrame(explanation_rows).to_csv(
            SHAP_FILE, index=False
        )

        print("SHAP completed.")
        print("\nFeature importance:")
        print(importance.to_string(index=False))

    except Exception as error:
        remove_old_shap_outputs()
        print(f"WARNING: SHAP generation failed: {error}")
        print("Anomaly results will still be saved.")

    try:
        target.to_csv(OUTPUT_FILE, index=False)
    except Exception as error:
        print(f"ERROR: Could not save anomaly results: {error}")
        return 1

    print("\nAnalysis completed.")
    print(f"Baseline rows used: {len(baseline_X)}")
    print(f"Target samples analyzed: {len(target)}")
    print(f"Results saved: {OUTPUT_FILE}")
    print(
        "Labels: 1 = not identified as anomalous; "
        "-1 = identified as anomalous."
    )
    print(
        "SHAP explains contributions to the Isolation Forest decision "
        "score, not malware probability."
    )
    print(
        "Dynamic risk score is a heuristic, not a calibrated probability."
    )
    print(f"Total time: {time.perf_counter() - started:.1f} seconds")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
