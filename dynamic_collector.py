import csv
import os
import re
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent

ADB = (
    Path(os.environ.get("LOCALAPPDATA", ""))
    / "Android"
    / "Sdk"
    / "platform-tools"
    / "adb.exe"
)

OUTPUT_FILE = BASE_DIR / "dynamic_features.csv"

SAMPLE_COUNT = 10
INTERVAL_SECONDS = 5

FEATURES = [
    "memory_used_percent",
    "process_count",
    "high_cpu_processes",
    "network_connection_count",
    "app_pss_kb",
    "app_rss_kb",
    "app_cpu_percent",
]


def run_adb(args, timeout=30):
    """Run an ADB command and return stdout, or None on failure."""
    if not ADB.is_file():
        raise FileNotFoundError(f"ADB not found: {ADB}")

    try:
        result = subprocess.run(
            [str(ADB), *map(str, args)],
            capture_output=True,
            text=True,
            errors="replace",
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        return None

    if result.returncode != 0:
        return None

    return result.stdout


def shell(args, timeout=30):
    return run_adb(["shell", *args], timeout=timeout)


def get_pid(package):
    """Return the process ID of the target application."""
    output = shell(["pidof", package])
    match = re.search(r"\b\d+\b", output or "")
    return int(match.group()) if match else None


def get_memory_usage():
    """Return emulator-wide memory utilization percentage."""
    output = shell(["cat", "/proc/meminfo"])

    if not output:
        return None

    total = re.search(r"MemTotal:\s+(\d+)", output)
    available = re.search(r"MemAvailable:\s+(\d+)", output)

    if not total or not available:
        return None

    total_kb = int(total.group(1))
    available_kb = int(available.group(1))

    if total_kb <= 0 or not 0 <= available_kb <= total_kb:
        return None

    return round(
        (total_kb - available_kb) / total_kb * 100,
        2,
    )


def get_process_count():
    """Count emulator-wide processes."""
    output = shell(["ps", "-A"])

    if not output:
        return None

    lines = [line for line in output.splitlines() if line.strip()]

    if lines and "PID" in lines[0].upper():
        lines = lines[1:]

    return len(lines)


def get_network_connections():
    """Count emulator-wide established IPv4 TCP connections."""
    output = shell(["cat", "/proc/net/tcp"])

    if output is None:
        return None

    lines = [line for line in output.splitlines() if line.strip()]

    if lines and "local_address" in lines[0].lower():
        lines = lines[1:]

    return sum(
        1
        for line in lines
        if len(line.split()) > 3
        and line.split()[3].upper() == "01"
    )


def parse_cpu_value(value):
    """Convert a CPU percentage to a non-negative number."""
    cleaned = value.strip().replace("%", "").replace(",", "")

    try:
        cpu = float(cleaned)
    except (ValueError, TypeError):
        return None

    if not 0 <= cpu <= 10000:
        return None

    return cpu


def parse_top(output):
    """Parse CPU usage rows from Android top output."""
    if not output:
        return None

    lines = output.splitlines()

    for header_index, line in enumerate(lines):
        headers = [
            item.strip().upper().rstrip(":")
            for item in line.split()
        ]

        pid_index = next(
            (
                i for i, item in enumerate(headers)
                if item == "PID"
            ),
            None,
        )

        cpu_index = next(
            (
                i for i, item in enumerate(headers)
                if item in ("%CPU", "CPU%", "CPU", "%CPU(S)")
                or "[%CPU]" in item
            ),
            None,
        )

        if pid_index is None or cpu_index is None:
            continue

        combined_state_cpu = "[%CPU]" in headers[cpu_index]
        rows = []

        for row in lines[header_index + 1:]:
            fields = row.split()

            if len(fields) <= pid_index:
                continue

            if not fields[pid_index].isdigit():
                continue

            
            row_cpu_index = cpu_index + 1 if combined_state_cpu else cpu_index

            if row_cpu_index >= len(fields):
                continue

            cpu = parse_cpu_value(fields[row_cpu_index])

            if cpu is not None:
                rows.append((int(fields[pid_index]), cpu))

        if rows:
            return rows

    return None


def get_top_rows():
    """Try several top command formats supported by Android."""
    commands = [
        ["top", "-b", "-n", "1", "-m", "100"],
        ["top", "-n", "1", "-m", "100"],
        ["top", "-n", "1"],
    ]

    for args in commands:
        output = shell(args, timeout=20)

        if not output:
            continue

        rows = parse_top(output)

        if rows is not None:
            return rows

    return None


def get_proc_cpu_ticks(pid):
    """
    Return process CPU ticks, system CPU ticks, and core count.
    Return None if the information is unavailable.
    """
    if pid is None:
        return None

    process_stat = shell(["cat", f"/proc/{pid}/stat"])
    system_stat = shell(["cat", "/proc/stat"])

    if not process_stat or not system_stat:
        return None

    # Process names may contain spaces; split after the final ')'.
    closing = process_stat.rfind(")")

    if closing < 0:
        return None

    fields = process_stat[closing + 1:].strip().split()

    # utime and stime are indices 11 and 12 after the process name.
    if len(fields) <= 12:
        return None

    try:
        process_ticks = int(fields[11]) + int(fields[12])
    except (ValueError, IndexError):
        return None

    system_lines = system_stat.splitlines()

    if not system_lines:
        return None

    cpu_line = system_lines[0].split()

    if not cpu_line or cpu_line[0] != "cpu" or len(cpu_line) < 2:
        return None

    try:
        total_ticks = sum(int(value) for value in cpu_line[1:])
    except ValueError:
        return None

    core_count = sum(
        1
        for line in system_lines
        if re.match(r"^cpu\d+\s", line)
    )

    if total_ticks <= 0 or process_ticks < 0 or core_count < 1:
        return None

    return process_ticks, total_ticks, core_count


def get_app_cpu(pid, previous_ticks=None):
    """
    Prefer CPU usage from top.
    Otherwise estimate CPU usage from process/system tick changes.
    """
    if pid is None:
        return None, previous_ticks

    rows = get_top_rows()

    if rows is not None:
        for row_pid, cpu in rows:
            if row_pid == pid:
                return round(cpu, 2), previous_ticks

    current_ticks = get_proc_cpu_ticks(pid)

    if current_ticks is None:
        return None, previous_ticks

    if previous_ticks is None:
        return None, current_ticks

    old_process, old_total, _ = previous_ticks
    new_process, new_total, new_cores = current_ticks

    process_delta = new_process - old_process
    total_delta = new_total - old_total

    if process_delta < 0 or total_delta <= 0:
        return None, current_ticks

    cpu_percent = (
        process_delta / total_delta
    ) * max(new_cores, 1) * 100

    if not 0 <= cpu_percent <= new_cores * 100 + 5:
        return None, current_ticks

    return round(cpu_percent, 2), current_ticks


def get_high_cpu_processes():
    """Count parsed processes reporting at least 10% CPU."""
    rows = get_top_rows()

    if rows is None:
        return None

    return sum(1 for _, cpu in rows if cpu >= 10)


def get_app_memory(package):
    """Return PSS and RSS in KB for the target application."""
    output = shell(
        ["dumpsys", "meminfo", package],
        timeout=40,
    )

    if not output:
        return None, None

    pss = None
    rss = None

    match = re.search(
        r"TOTAL\s+PSS:\s*([\d,]+)",
        output,
        re.IGNORECASE,
    )

    if match:
        pss = int(match.group(1).replace(",", ""))

    match = re.search(
        r"TOTAL\s+RSS:\s*([\d,]+)",
        output,
        re.IGNORECASE,
    )

    if match:
        rss = int(match.group(1).replace(",", ""))

    # Fallback for Android output containing a numeric TOTAL row.
    # This estimates PSS only; it does not infer RSS.
    if pss is None:
        for line in output.splitlines():
            fields = line.split()

            if fields and fields[0].upper() == "TOTAL":
                numbers = []

                for field in fields[1:]:
                    if re.fullmatch(r"[\d,]+", field):
                        numbers.append(
                            int(field.replace(",", ""))
                        )
                    else:
                        break

                if numbers:
                    pss = numbers[0]

                break

    return pss, rss


def collect_features(package, previous_ticks=None):
    """Collect one sample of the seven dynamic features."""
    pid = get_pid(package)

    pss, rss = get_app_memory(package)
    cpu, next_ticks = get_app_cpu(pid, previous_ticks)

    row = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "package_name": package,
        "app_pid": pid,
        "memory_used_percent": get_memory_usage(),
        "process_count": get_process_count(),
        "high_cpu_processes": get_high_cpu_processes(),
        "network_connection_count": get_network_connections(),
        "app_pss_kb": pss,
        "app_rss_kb": rss,
        "app_cpu_percent": cpu,
    }

    return row, next_ticks


def main():
    package = (
        sys.argv[1].strip()
        if len(sys.argv) >= 2
        else input("Enter installed package name: ").strip()
    )

    if not re.fullmatch(
        r"[A-Za-z0-9_]+(?:\.[A-Za-z0-9_]+)+",
        package,
    ):
        print("ERROR: Invalid Android package name.")
        sys.exit(1)

    try:
        devices = run_adb(["devices"])
    except FileNotFoundError as error:
        print(f"ERROR: {error}")
        sys.exit(1)

    ready = [
        line.split()[0]
        for line in (devices or "").splitlines()[1:]
        if len(line.split()) >= 2
        and line.split()[1] == "device"
    ]

    if len(ready) != 1:
        print(
            "ERROR: Expected exactly one ready device; "
            f"found {ready}"
        )
        print("Start the Android emulator and check ADB connectivity.")
        sys.exit(1)

    installed = shell(["pm", "path", package])

    if not installed or "package:" not in installed:
        print(f"ERROR: Package is not installed: {package}")
        sys.exit(1)

    # Retry process verification. This block must stay inside main().
    initial_pid = None

    for attempt in range(10):
        initial_pid = get_pid(package)

        if initial_pid is not None:
            break

        print(
            f"Waiting for {package} process "
            f"({attempt + 1}/10)..."
        )
        time.sleep(2)

    if initial_pid is None:
        print(
            f"ERROR: Could not find a running process for {package}. "
            "Open the app in the emulator, keep it open, and try again."
        )
        sys.exit(1)

    print("\nTraceIQ Dynamic Monitoring")
    print(f"Package: {package}")
    print(f"Samples: {SAMPLE_COUNT}")
    print(f"Interval: {INTERVAL_SECONDS} seconds\n")

    rows = []
    previous_pid = initial_pid
    previous_ticks = get_proc_cpu_ticks(initial_pid)

    for index in range(SAMPLE_COUNT):
        if index > 0:
            time.sleep(INTERVAL_SECONDS)

        print(f"Collecting sample {index + 1}/{SAMPLE_COUNT}...")

        current_pid = get_pid(package)

        # Reset CPU history if the target process restarts.
        if current_pid != previous_pid:
            previous_ticks = (
                get_proc_cpu_ticks(current_pid)
                if current_pid is not None
                else None
            )
            previous_pid = current_pid

        row, next_ticks = collect_features(
            package,
            previous_ticks,
        )

        rows.append(row)

        if next_ticks is not None:
            previous_ticks = next_ticks

        print(f"  PID: {row['app_pid']}")
        print(f"  PSS: {row['app_pss_kb']} KB")
        print(f"  RSS: {row['app_rss_kb']} KB")
        print(f"  CPU: {row['app_cpu_percent']}%")
        print(
            "  High-CPU processes: "
            f"{row['high_cpu_processes']}"
        )

    with OUTPUT_FILE.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "timestamp",
                "package_name",
                "app_pid",
                *FEATURES,
            ],
        )

        writer.writeheader()
        writer.writerows(rows)

    print(f"\nSaved {len(rows)} samples to: {OUTPUT_FILE}")

    for feature in FEATURES:
        valid = sum(row[feature] is not None for row in rows)
        print(f"Valid {feature}: {valid}/{len(rows)}")

    print(
        "\nNote: memory, process count, network connections, "
        "and high-CPU process counts are emulator-wide."
    )
    print(
        "Unavailable measurements remain blank; "
        "they are not replaced with zero."
    )


if __name__ == "__main__":
    main()