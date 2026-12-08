
import os
import sys
import time
import uuid
import hashlib
import subprocess
from pathlib import Path
from datetime import datetime, timezone

import pandas as pd
from androguard.core.apk import APK

BASE_DIR = Path(__file__).resolve().parent
APK_DIR = BASE_DIR / "baseline_apks"
BASELINE_FILE = BASE_DIR / "baseline_dataset.csv"
DYNAMIC_SCRIPT = BASE_DIR / "dynamic_collector.py"
DYNAMIC_FILE = BASE_DIR / "dynamic_features.csv"

FEATURES = [
    "memory_used_percent",
    "process_count",
    "high_cpu_processes",
    "network_connection_count",
    "app_pss_kb",
    "app_rss_kb",
    "app_cpu_percent",
]

ADB = (
    Path(os.environ["LOCALAPPDATA"])
    / "Android" / "Sdk" / "platform-tools" / "adb.exe"
    if os.environ.get("LOCALAPPDATA")
    else None
)


def run_command(command, timeout=120):
    result = subprocess.run(
        [str(item) for item in command],
        capture_output=True,
        text=True,
        errors="replace",
        timeout=timeout,
    )

    if result.returncode != 0:
        raise RuntimeError(
            f"Command failed: {subprocess.list2cmdline([str(x) for x in command])}\n"
            f"{result.stderr.strip() or result.stdout.strip()}"
        )

    return result.stdout.strip()


def get_device():
    if ADB is None or not ADB.exists():
        raise FileNotFoundError(f"ADB not found: {ADB}")

    output = run_command([ADB, "devices"])
    devices = [
        line.split()[0]
        for line in output.splitlines()[1:]
        if len(line.split()) >= 2 and line.split()[1] == "device"
    ]

    if len(devices) != 1:
        raise RuntimeError(
            f"Expected exactly one ready Android device; found: {devices}"
        )

    return devices[0]


def get_package(apk_path):
    apk = APK(str(apk_path))
    package = apk.get_package()

    if not package:
        raise RuntimeError(f"No package name found in {apk_path.name}")

    return package


def sha256_file(path):
    digest = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def launch_and_check(apk_path, package, device):
    print(f"Installing {apk_path.name}...")

    print(run_command(
        [ADB, "-s", device, "install", "-r", apk_path],
        timeout=180,
    ))

    print(f"Launching {package}...")

    run_command([
        ADB, "-s", device, "shell", "monkey",
        "-p", package,
        "-c", "android.intent.category.LAUNCHER",
        "1",
    ], timeout=60)

    for _ in range(8):
        time.sleep(2)
        result = subprocess.run(
            [str(ADB), "-s", device, "shell", "pidof", package],
            capture_output=True,
            text=True,
            timeout=30,
        )

        if result.returncode == 0 and result.stdout.strip():
            return

    raise RuntimeError(
        f"Installed but could not verify running process for {package}. "
        "Open the app manually and check whether it stays open."
    )


def collect_one(apk_path, device):
    package = get_package(apk_path)
    apk_hash = sha256_file(apk_path)

    print("\n" + "=" * 55)
    print(f"APK: {apk_path.name}")
    print(f"Package: {package}")
    print(f"SHA-256: {apk_hash}")
    print("=" * 55)

    launch_and_check(apk_path, package, device)

    if not DYNAMIC_SCRIPT.exists():
        raise FileNotFoundError(f"Missing collector: {DYNAMIC_SCRIPT}")

    if DYNAMIC_FILE.exists():
        DYNAMIC_FILE.unlink()

    result = subprocess.run(
        [sys.executable, str(DYNAMIC_SCRIPT), package],
        cwd=str(BASE_DIR),
        capture_output=True,
        text=True,
        timeout=240,
        errors="replace",
    )

    if result.stdout.strip():
        print(result.stdout.strip())

    if result.returncode != 0:
        raise RuntimeError(
            f"Collector failed for {package}:\n"
            f"{result.stderr.strip() or result.stdout.strip()}"
        )

    if not DYNAMIC_FILE.exists():
        raise RuntimeError("Collector did not create dynamic_features.csv")

    data = pd.read_csv(DYNAMIC_FILE)

    if data.empty:
        raise RuntimeError("No dynamic samples were collected")

    data = data[data["package_name"].astype(str) == package].copy()

    missing_columns = [f for f in FEATURES if f not in data.columns]
    if missing_columns:
        raise RuntimeError(f"Missing features: {missing_columns}")

    for feature in FEATURES:
        data[feature] = pd.to_numeric(data[feature], errors="coerce")

    data[FEATURES] = data[FEATURES].replace(
        [float("inf"), float("-inf")], float("nan")
    )

    # Do not silently replace unavailable measurements with zero.
    data = data.dropna(subset=FEATURES).copy()

    if data.empty:
        raise RuntimeError("No rows have all seven valid features")

    # Basic range validation. CPU can exceed 100% on multicore devices.
    data = data[data["memory_used_percent"].between(0, 100)]

    nonnegative = [
        "process_count",
        "high_cpu_processes",
        "network_connection_count",
        "app_pss_kb",
        "app_rss_kb",
        "app_cpu_percent",
    ]

    for feature in nonnegative:
        data = data[data[feature] >= 0]

    if data.empty:
        raise RuntimeError("No rows remain after feature validation")

    data["baseline_label"] = "benign_assumed"
    data["label_basis"] = (
        "Candidate selected from repository; not independently malware-verified"
    )
    data["baseline_package"] = package
    data["source_apk"] = apk_path.name
    data["apk_sha256"] = apk_hash
    data["baseline_run_id"] = str(uuid.uuid4())
    data["collected_at_utc"] = datetime.now(timezone.utc).isoformat()

    print(f"Valid samples: {len(data)}")
    return data


def save_baseline(new_data):
    if not new_data:
        print("No new samples. Existing baseline was not changed.")
        return

    incoming = pd.concat(new_data, ignore_index=True)

    if BASELINE_FILE.exists():
        old = pd.read_csv(BASELINE_FILE)

        # Back up the current baseline before modifying it.
        backup = BASE_DIR / (
            "baseline_dataset_preupdate_"
            + datetime.now().strftime("%Y%m%d_%H%M%S")
            + ".csv"
        )
        old.to_csv(backup, index=False)
        print(f"Previous baseline backed up to: {backup}")

        # Replace only packages successfully recollected in this run.
        refreshed = set(incoming["baseline_package"].astype(str))

        if "baseline_package" in old.columns:
            old = old[
                ~old["baseline_package"].astype(str).isin(refreshed)
            ].copy()

        combined = pd.concat([old, incoming], ignore_index=True, sort=False)
    else:
        combined = incoming

    temp_file = BASELINE_FILE.with_suffix(".tmp.csv")
    combined.to_csv(temp_file, index=False)
    temp_file.replace(BASELINE_FILE)

    print("\nBaseline saved.")
    print(f"Rows collected this run: {len(incoming)}")
    print(f"Total rows: {len(combined)}")
    print(f"Distinct packages: {combined['baseline_package'].nunique()}")


def main():
    if not APK_DIR.exists():
        raise FileNotFoundError(f"APK folder not found: {APK_DIR}")

    apk_files = sorted(
        path for path in APK_DIR.iterdir()
        if path.is_file() and path.suffix.lower() == ".apk"
    )

    if not apk_files:
        raise RuntimeError(f"No APK files found in {APK_DIR}")

    device = get_device()
    print(f"Device: {device}")
    print(f"APK files found: {len(apk_files)}")

    collected = []
    failures = []

    for apk_path in apk_files:
        try:
            collected.append(collect_one(apk_path, device))
        except Exception as error:
            failures.append((apk_path.name, str(error)))
            print(f"\nFAILED: {apk_path.name}\n{error}")

    save_baseline(collected)

    if failures:
        print("\nCollection failures:")
        for name, reason in failures:
            print(f"- {name}: {reason}")

    if not collected:
        sys.exit("No APKs were collected successfully.")

    if failures:
        print("\nReview failed apps before relying on the baseline.")
    else:
        print("\nAll APKs were collected successfully.")


if __name__ == "__main__":
    main()
