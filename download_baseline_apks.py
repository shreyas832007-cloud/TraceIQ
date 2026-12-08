
import hashlib
import json
import urllib.request
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent
APK_DIR = PROJECT_DIR / "baseline_apks"
INDEX_URL = "https://f-droid.org/repo/index-v1.json"

# Start with a small, varied batch. You can add more package IDs later.
CANDIDATE_APPS = [
    "com.termux",
    "org.wikipedia",
    "org.videolan.vlc",
    "org.kde.kdeconnect_tp",
    "com.aurora.store",
    "org.mozilla.fennec_fdroid",
    "com.simplemobiletools.filemanager",
    "com.nononsenseapps.feeder",
    "org.tasks",
    "com.fsck.k9",
]

def fetch_json(url):
    request = urllib.request.Request(
        url,
        headers={"User-Agent": "TraceIQ-Baseline-Builder/1.0"}
    )
    with urllib.request.urlopen(request, timeout=40) as response:
        return json.loads(response.read().decode("utf-8"))

def download_file(url, destination):
    request = urllib.request.Request(
        url,
        headers={"User-Agent": "TraceIQ-Baseline-Builder/1.0"}
    )
    with urllib.request.urlopen(request, timeout=90) as response:
        data = response.read()

    if not data:
        raise ValueError("Downloaded file is empty.")

    destination.write_bytes(data)
    return data

def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

def main():
    APK_DIR.mkdir(parents=True, exist_ok=True)
    manifest_path = PROJECT_DIR / "baseline_download_manifest.csv"

    print("Fetching F-Droid repository index...")
    try:
        index = fetch_json(INDEX_URL)
    except Exception as exc:
        print(f"Could not fetch repository index: {exc}")
        return

    packages = index.get("packages", {})
    apps = {
        app.get("packageName"): app
        for app in index.get("apps", [])
        if app.get("packageName")
    }

    existing_hashes = set()
    for apk in APK_DIR.glob("*.apk"):
        try:
            existing_hashes.add(sha256_file(apk))
        except OSError:
            pass

    records = []
    downloaded = 0

    for package_name in CANDIDATE_APPS:
        print(f"\nChecking: {package_name}")

        versions = packages.get(package_name, [])
        if not versions:
            print("  Skipped: package not found in current index.")
            records.append({
                "package_name": package_name,
                "status": "not_found",
                "apk_file": "",
                "version_name": "",
                "version_code": "",
                "sha256": "",
                "expected_sha256": "",
            })
            continue

        # Prefer the highest indexed version code.
        version = max(
            versions,
            key=lambda item: int(item.get("versionCode", 0))
        )

        apk_name = version.get("apkName")
        expected_hash = str(version.get("hash", "")).lower()
        hash_type = str(version.get("hashType", "")).lower()
        version_name = version.get("versionName", "")
        version_code = version.get("versionCode", "")

        if not apk_name or "/" in apk_name or "\\" in apk_name:
            print("  Skipped: invalid APK filename in index.")
            continue

        destination = APK_DIR / apk_name

        if destination.exists():
            actual_hash = sha256_file(destination)
            if hash_type == "sha256" and actual_hash != expected_hash:
                print("  Skipped: existing APK checksum does not match.")
                status = "checksum_mismatch_existing"
            else:
                print("  Already present; skipping download.")
                status = "already_present"
        else:
            url = "https://f-droid.org/repo/" + apk_name
            try:
                download_file(url, destination)
                actual_hash = sha256_file(destination)

                if hash_type == "sha256" and actual_hash != expected_hash:
                    destination.unlink(missing_ok=True)
                    raise ValueError("SHA-256 checksum mismatch.")

                if actual_hash in existing_hashes:
                    destination.unlink(missing_ok=True)
                    print("  Duplicate APK content; removed duplicate.")
                    status = "duplicate_content"
                else:
                    existing_hashes.add(actual_hash)
                    downloaded += 1
                    print(f"  Downloaded: {apk_name}")
                    status = "downloaded"

            except Exception as exc:
                destination.unlink(missing_ok=True)
                print(f"  Download failed: {exc}")
                actual_hash = ""
                status = "failed"

        records.append({
            "package_name": package_name,
            "status": status,
            "apk_file": apk_name,
            "version_name": version_name,
            "version_code": version_code,
            "sha256": actual_hash if destination.exists() else "",
            "expected_sha256": expected_hash,
        })

    import csv

    fields = [
        "package_name", "status", "apk_file",
        "version_name", "version_code",
        "sha256", "expected_sha256"
    ]

    with manifest_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)

    print("\nDownload stage complete.")
    print(f"New APKs downloaded: {downloaded}")
    print(f"APK folder: {APK_DIR}")
    print(f"Download manifest: {manifest_path}")
    print("\nReview the downloaded APKs before running baseline collection.")
    print("A repository source alone does not prove an APK is benign.")

if __name__ == "__main__":
    main()
