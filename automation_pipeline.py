
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd
from androguard.core.apk import APK


# ============================================================
# TraceIQ - Automatic APK Analysis Pipeline
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

ADB = (
    Path(os.environ["LOCALAPPDATA"])
    / "Android"
    / "Sdk"
    / "platform-tools"
    / "adb.exe"
    if os.environ.get("LOCALAPPDATA")
    else None
)

COLLECTOR = BASE_DIR / "dynamic_collector.py"
ANALYZER = BASE_DIR / "dynamic_anomaly.py"
BASELINE = BASE_DIR / "baseline_dataset.csv"

FEATURES_FILE = BASE_DIR / "dynamic_features.csv"
RESULTS_FILE = BASE_DIR / "dynamic_anomaly_results.csv"
SHAP_FILE = BASE_DIR / "shap_explanations.csv"
SHAP_IMPORTANCE_FILE = BASE_DIR / "shap_feature_importance.csv"

OUTPUTS = [
    FEATURES_FILE,
    RESULTS_FILE,
    SHAP_FILE,
    SHAP_IMPORTANCE_FILE,
]


class PipelineError(RuntimeError):
    """Raised when automatic analysis cannot continue."""


# ============================================================
# COMMAND EXECUTION
# ============================================================

def run_command(command, timeout=180):
    command = [str(part) for part in command]

    try:
        result = subprocess.run(
            command,
            cwd=str(BASE_DIR),
            capture_output=True,
            text=True,
            errors="replace",
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise PipelineError(
            f"Command timed out after {timeout} seconds:\n"
            f"{subprocess.list2cmdline(command)}"
        ) from exc
    except OSError as exc:
        raise PipelineError(
            f"Could not start command:\n"
            f"{subprocess.list2cmdline(command)}\n{exc}"
        ) from exc

    if result.returncode != 0:
        details = (
            (result.stdout or "")
            + "\n"
            + (result.stderr or "")
        ).strip()

        raise PipelineError(
            f"Command failed:\n"
            f"{subprocess.list2cmdline(command)}\n"
            f"Exit code: {result.returncode}\n"
            f"Details: {details or 'No error details returned'}"
        )

    return result.stdout.strip()


def adb(*args, timeout=30):
    if ADB is None or not ADB.is_file():
        raise PipelineError(
            f"ADB was not found at: {ADB}\n"
            "Check the Android SDK Platform-Tools installation."
        )

    return run_command([str(ADB), *args], timeout=timeout)


def device_adb(device, *args, timeout=30):
    return adb("-s", device, *args, timeout=timeout)


def try_device_adb(device, *args, timeout=30):
    command = [
        str(ADB),
        "-s",
        device,
        *[str(part) for part in args],
    ]

    try:
        return subprocess.run(
            command,
            cwd=str(BASE_DIR),
            capture_output=True,
            text=True,
            errors="replace",
            timeout=timeout,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise PipelineError(
            f"Could not complete ADB process check: {exc}"
        ) from exc


# ============================================================
# APK PACKAGE IDENTIFICATION
# ============================================================

def get_package_name(apk_path):
    try:
        apk = APK(str(apk_path))
        package = apk.get_package()
    except Exception as exc:
        raise PipelineError(
            f"Could not read the APK manifest: {exc}"
        ) from exc

    package_pattern = r"[A-Za-z0-9_]+(?:\.[A-Za-z0-9_]+)+"

    if not package or not re.fullmatch(package_pattern, package):
        raise PipelineError(
            "The uploaded APK does not have a valid package name."
        )

    return package


# ============================================================
# EMULATOR DETECTION
# ============================================================

def select_emulator():
    if ADB is None or not ADB.is_file():
        raise PipelineError(
            f"ADB was not found at: {ADB}\n"
            "Check that Android SDK Platform-Tools is installed."
        )

    output = adb("devices")
    devices = []

    for line in output.splitlines()[1:]:
        fields = line.split()

        if len(fields) == 2 and fields[1] == "device":
            devices.append(fields[0])

    emulators = [
        device for device in devices
        if device.startswith("emulator-")
    ]

    if len(emulators) != 1:
        raise PipelineError(
            "TraceIQ requires exactly one ready Android emulator.\n"
            f"Detected ready emulators: {emulators or 'none'}.\n"
            "Start one emulator, wait for its home screen, "
            "and check 'adb devices'."
        )

    return emulators[0]


# ============================================================
# APP PROCESS CHECK
# ============================================================

def find_app_process(device, package):
    pid_result = try_device_adb(
        device, "shell", "pidof", package, timeout=20
    )

    pid_text = (pid_result.stdout or "").strip()

    if pid_result.returncode == 0 and re.search(r"\d+", pid_text):
        return pid_text

    ps_result = try_device_adb(
        device, "shell", "ps", "-A", timeout=30
    )

    ps_text = (ps_result.stdout or "").strip()

    if ps_result.returncode == 0:
        matches = []

        for line in ps_text.splitlines():
            fields = line.split()

            if fields and any(
                field == package or field.startswith(package + ":")
                for field in fields
            ):
                matches.append(line.strip())

        if matches:
            return "\n".join(matches)

    return ""


def launch_and_verify(device, package, report):
    report("Sending app launch command...")

    launch_result = device_adb(
        device,
        "shell",
        "monkey",
        "-p",
        package,
        "-c",
        "android.intent.category.LAUNCHER",
        "1",
        timeout=60,
    )

    report("Waiting for the app process...")

    for _ in range(10):
        time.sleep(2)

        if find_app_process(device, package):
            report("App launch verified.")
            return

    activity_result = try_device_adb(
        device,
        "shell",
        "cmd",
        "package",
        "resolve-activity",
        "--brief",
        "-c",
        "android.intent.category.LAUNCHER",
        package,
        timeout=30,
    )

    activity_info = (
        activity_result.stdout or activity_result.stderr or ""
    ).strip()

    raise PipelineError(
        f"The APK was installed, but its process could not be "
        f"verified for package: {package}\n\n"
        f"Launch output:\n{launch_result}\n\n"
        f"Launcher resolution:\n"
        f"{activity_info or 'No launcher details returned'}\n\n"
        "Check whether the app stays open in the emulator. "
        "It may have crashed, closed immediately, or lack a "
        "working launcher activity."
    )


# ============================================================
# MAIN PIPELINE WITH STAGE TIMING
# ============================================================

def run_pipeline(apk_path, progress=None):
    total_start = time.perf_counter()
    stage_start = time.perf_counter()

    def report(message):
        print(message, flush=True)

        if progress is not None:
            progress(message)

    def timed_report(message):
        nonlocal stage_start

        elapsed = time.perf_counter() - stage_start
        report(f"{message} | Previous stage: {elapsed:.1f} seconds")
        stage_start = time.perf_counter()

    apk_path = Path(apk_path).resolve()

    # Validate inputs
    if not apk_path.is_file():
        raise PipelineError(
            f"The APK file does not exist: {apk_path}"
        )

    if apk_path.suffix.lower() != ".apk":
        raise PipelineError("Please provide an APK file.")

    for required_file in (COLLECTOR, ANALYZER, BASELINE):
        if not required_file.is_file():
            raise PipelineError(
                f"Required file not found: {required_file.name}"
            )

    # Identify APK and emulator
    package = get_package_name(apk_path)
    device = select_emulator()

    report(f"APK package identified: {package}")
    report(f"Using emulator: {device}")

    # Clear previous outputs
    for output in OUTPUTS:
        try:
            output.unlink(missing_ok=True)
        except OSError as exc:
            raise PipelineError(
                f"Could not clear previous output "
                f"{output.name}: {exc}"
            ) from exc

    # Install APK
    timed_report("Installing APK in the emulator")

    install_output = device_adb(
        device,
        "install",
        "-r",
        str(apk_path),
        timeout=180,
    )

    if "success" not in install_output.lower():
        raise PipelineError(
            "ADB did not confirm APK installation.\n"
            f"{install_output}"
        )

    report("APK installation completed.")

    installed = device_adb(
        device,
        "shell",
        "pm",
        "path",
        package,
        timeout=30,
    )

    if "package:" not in installed:
        raise PipelineError(
            f"Package {package} was not found after installation."
        )

    # Launch app
    timed_report("Launching and verifying the app")
    launch_and_verify(device, package, report)

    # Collect dynamic features
    timed_report("Starting dynamic sample collection")

    collector_output = run_command(
        [
            sys.executable,
            str(COLLECTOR),
            package,
        ],
        timeout=240,
    )

    if collector_output:
        print(collector_output, flush=True)

    if not FEATURES_FILE.is_file():
        raise PipelineError(
            "The collector did not create dynamic_features.csv."
        )

    try:
        features = pd.read_csv(FEATURES_FILE)
    except Exception as exc:
        raise PipelineError(
            f"Could not read dynamic_features.csv: {exc}"
        ) from exc

    if features.empty:
        raise PipelineError(
            "The dynamic collector produced no samples."
        )

    if "package_name" not in features.columns:
        raise PipelineError(
            "Dynamic features do not contain a package_name column."
        )

    collected_packages = set(
        features["package_name"]
        .dropna()
        .astype(str)
        .str.strip()
    )

    if collected_packages != {package}:
        raise PipelineError(
            "Collected samples do not match the uploaded APK.\n"
            f"Expected package: {package}\n"
            f"Found packages: {sorted(collected_packages)}"
        )

    timed_report(
        f"Dynamic collection completed: {len(features)} samples"
    )

    # Isolation Forest and SHAP
    timed_report("Starting Isolation Forest and SHAP analysis")

    analyzer_output = run_command(
        [
            sys.executable,
            str(ANALYZER),
        ],
        timeout=360,
    )

    if analyzer_output:
        print(analyzer_output, flush=True)

    # Validate anomaly results
    if not RESULTS_FILE.is_file():
        raise PipelineError(
            "Anomaly analysis did not create "
            "dynamic_anomaly_results.csv."
        )

    try:
        results = pd.read_csv(RESULTS_FILE)
    except Exception as exc:
        raise PipelineError(
            f"Could not read anomaly results: {exc}"
        ) from exc

    if results.empty:
        raise PipelineError(
            "The anomaly results file is empty."
        )

    if "package_name" not in results.columns:
        raise PipelineError(
            "Anomaly results do not contain a package_name column."
        )

    result_packages = set(
        results["package_name"]
        .dropna()
        .astype(str)
        .str.strip()
    )

    if result_packages != {package}:
        raise PipelineError(
            "Anomaly results do not match the uploaded APK.\n"
            f"Expected package: {package}\n"
            f"Found packages: {sorted(result_packages)}"
        )

    # Validate SHAP files
    shap_available = False

    if SHAP_FILE.is_file() and SHAP_IMPORTANCE_FILE.is_file():
        try:
            shap_rows = pd.read_csv(SHAP_FILE)
            importance_rows = pd.read_csv(SHAP_IMPORTANCE_FILE)

            shap_available = (
                not shap_rows.empty
                and not importance_rows.empty
            )
        except Exception:
            shap_available = False

    timed_report("Analysis completed successfully")

    total_elapsed = time.perf_counter() - total_start
    report(f"TOTAL PIPELINE TIME: {total_elapsed:.1f} seconds")

    return {
        "package_name": package,
        "emulator": device,
        "samples": len(features),
        "collector_output": collector_output,
        "analyzer_output": analyzer_output,
        "shap_available": shap_available,
        "total_seconds": round(total_elapsed, 1),
    }


if __name__ == "__main__":
    print(
        "This module is normally called by app.py. "
        "Upload an APK through the TraceIQ dashboard to run it."
    )
