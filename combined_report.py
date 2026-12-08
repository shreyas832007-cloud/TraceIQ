
import os
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

STATIC_FILE = os.path.join(BASE_DIR, "static_features.csv")
DYNAMIC_FILE = os.path.join(BASE_DIR, "dynamic_anomaly_results.csv")


def format_value(value, decimals=2):
    """Format a value safely for display."""
    if pd.isna(value):
        return "N/A"

    try:
        return f"{float(value):.{decimals}f}"
    except (TypeError, ValueError):
        return str(value)


def main():
    print("\n" + "=" * 55)
    print("TraceIQ - Combined Risk Report")
    print("=" * 55)

    # Check result files
    for file_path in (STATIC_FILE, DYNAMIC_FILE):
        if not os.path.isfile(file_path):
            print(f"ERROR: File not found: {file_path}")
            return

    # Load result files
    try:
        static_data = pd.read_csv(STATIC_FILE)
        dynamic_data = pd.read_csv(DYNAMIC_FILE)
    except Exception as error:
        print(f"ERROR: Could not read result files: {error}")
        return

    if static_data.empty or dynamic_data.empty:
        print("ERROR: Static or dynamic result file is empty.")
        return

    required_static = ["package_name", "static_risk_score"]
    required_dynamic = [
        "timestamp",
        "package_name",
        "dynamic_risk_score",
        "anomaly_label",
        "anomaly_score",
    ]

    missing_static = [
        col for col in required_static if col not in static_data.columns
    ]
    missing_dynamic = [
        col for col in required_dynamic if col not in dynamic_data.columns
    ]

    if missing_static or missing_dynamic:
        print(f"ERROR: Missing static columns: {missing_static}")
        print(f"ERROR: Missing dynamic columns: {missing_dynamic}")
        return

    # Get the static result
    static = static_data.iloc[0]
    static_package = str(static["package_name"]).strip()

    # Select the latest dynamic observation
    dynamic_data["_parsed_timestamp"] = pd.to_datetime(
        dynamic_data["timestamp"], errors="coerce"
    )

    valid_timestamps = dynamic_data["_parsed_timestamp"].notna()

    if valid_timestamps.any():
        dynamic = (
            dynamic_data.loc[valid_timestamps]
            .sort_values("_parsed_timestamp")
            .iloc[-1]
        )
    else:
        dynamic = dynamic_data.iloc[-1]

    dynamic_package = str(dynamic["package_name"]).strip()

    # Ensure results belong to the same application
    if static_package != dynamic_package:
        print("\nERROR: Static and dynamic results belong to different apps.")
        print(f"Static package:  {static_package}")
        print(f"Dynamic package: {dynamic_package}")
        print(
            "Run static and dynamic analysis for the same APK before "
            "generating a combined report."
        )
        return

    # Convert scores to numeric values
    static_score = pd.to_numeric(
        pd.Series([static["static_risk_score"]]), errors="coerce"
    ).iloc[0]

    dynamic_score = pd.to_numeric(
        pd.Series([dynamic["dynamic_risk_score"]]), errors="coerce"
    ).iloc[0]

    if pd.isna(static_score) or pd.isna(dynamic_score):
        print("ERROR: Cannot calculate combined score because a score is missing.")
        return

    # Existing prototype formula: equal weighting
    combined_score = (float(static_score) + float(dynamic_score)) / 2
    combined_score = max(0.0, min(100.0, combined_score))

    # Use the dashboard's existing thresholds if available in your project.
    # These default thresholds are only a fallback.
    if combined_score < 35:
        combined_level = "LOW"
    elif combined_score < 65:
        combined_level = "MEDIUM"
    else:
        combined_level = "HIGH"

    # Application details
    print("\n--- Application Details ---")
    print(f"Package Name: {static_package}")
    print(f"Latest Dynamic Timestamp: {dynamic.get('timestamp', 'N/A')}")

    # Static analysis
    print("\n--- Static Analysis ---")
    print(f"Total Permissions: {static.get('total_permissions', 'N/A')}")
    print(
        f"Sensitive Permissions: "
        f"{static.get('sensitive_permissions', 'N/A')}"
    )
    print(f"Activities: {static.get('activities', 'N/A')}")
    print(f"Services: {static.get('services', 'N/A')}")
    print(f"Receivers: {static.get('receivers', 'N/A')}")
    print(f"Providers: {static.get('providers', 'N/A')}")
    print(
        f"Exported Components: "
        f"{static.get('exported_components', 'N/A')}"
    )
    print(
        f"Static Risk Score: {format_value(static_score)}/100"
    )
    print(
        f"Static Risk Level: "
        f"{static.get('static_risk_level', 'N/A')}"
    )

    # Dynamic analysis
    print("\n--- Dynamic Analysis ---")
    print(
        f"Memory Used: "
        f"{format_value(dynamic.get('memory_used_percent'))}%"
    )
    print(f"Process Count: {dynamic.get('process_count', 'N/A')}")
    print(
        f"High CPU Processes: "
        f"{dynamic.get('high_cpu_processes', 'N/A')}"
    )
    print(
        f"Network Connection Count: "
        f"{dynamic.get('network_connection_count', 'N/A')}"
    )
    print(f"App PSS (KB): {dynamic.get('app_pss_kb', 'N/A')}")
    print(f"App RSS (KB): {dynamic.get('app_rss_kb', 'N/A')}")
    print(
        f"App CPU (%): "
        f"{format_value(dynamic.get('app_cpu_percent'))}"
    )
    print(
        f"Dynamic Risk Score: {format_value(dynamic_score)}/100"
    )

    # Anomaly classification
    label_value = pd.to_numeric(
        pd.Series([dynamic.get("anomaly_label")]), errors="coerce"
    ).iloc[0]

    if pd.notna(label_value) and int(label_value) == -1:
        classification = "Flagged as anomalous"
    elif pd.notna(label_value) and int(label_value) == 1:
        classification = "Not flagged as anomalous"
    else:
        classification = "Unknown"

    print(f"Anomaly Label: {format_value(label_value, 0)}")
    print(f"Anomaly Classification: {classification}")
    print(
        f"Isolation Forest Decision Score: "
        f"{format_value(dynamic.get('anomaly_score'), 6)}"
    )

    # Combined report
    print("\n--- Combined Assessment ---")
    print(f"Combined Risk Score: {combined_score:.2f}/100")
    print(f"Combined Risk Level: {combined_level}")
    print("Scoring Formula: (Static Score + Dynamic Score) / 2")

    # Limitations
    print("\n--- Important Notes ---")
    print("The combined score is a prototype heuristic, not a malware probability.")
    print("An anomaly label does not confirm that an app is malicious.")
    print("Some dynamic measurements may reflect emulator-wide activity.")
    print("Risk levels depend on the configured score thresholds.")

    print("\n" + "=" * 55)
    print("Report completed.")
    print("=" * 55)


if __name__ == "__main__":
    main()
