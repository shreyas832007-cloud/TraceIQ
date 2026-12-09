import os
import csv

from androguard.core.apk import APK


# ============================================================
# CONFIGURATION
# ============================================================

APK_PATH = "sample.apk"
OUTPUT_FILE = "static_features.csv"


# ============================================================
# DANGEROUS / SENSITIVE PERMISSIONS
# ============================================================

DANGEROUS_PERMISSIONS = {
    "android.permission.READ_SMS",
    "android.permission.SEND_SMS",
    "android.permission.RECEIVE_SMS",
    "android.permission.READ_CONTACTS",
    "android.permission.WRITE_CONTACTS",
    "android.permission.READ_CALL_LOG",
    "android.permission.WRITE_CALL_LOG",
    "android.permission.CALL_PHONE",
    "android.permission.RECORD_AUDIO",
    "android.permission.CAMERA",
    "android.permission.ACCESS_FINE_LOCATION",
    "android.permission.ACCESS_COARSE_LOCATION",
    "android.permission.READ_PHONE_STATE",
    "android.permission.READ_PHONE_NUMBERS",
    "android.permission.READ_EXTERNAL_STORAGE",
    "android.permission.WRITE_EXTERNAL_STORAGE",
    "android.permission.INTERNET",
    "android.permission.RECEIVE_BOOT_COMPLETED",
    "android.permission.REQUEST_INSTALL_PACKAGES",
    "android.permission.SYSTEM_ALERT_WINDOW",
    "android.permission.BIND_ACCESSIBILITY_SERVICE",
}


# ============================================================
# STATIC ANALYSIS FUNCTION
# ============================================================

def analyze_apk(apk_path):

    # Check whether APK exists
    if not os.path.exists(apk_path):
        print(f"APK not found: {apk_path}")
        return None

    try:

        # ----------------------------------------------------
        # Load APK
        # ----------------------------------------------------

        apk = APK(apk_path)

        print("\nAPK loaded successfully.")
        print(f"Package Name: {apk.get_package()}")
        print(f"App Name: {apk.get_app_name()}")
        print(f"Version Name: {apk.get_androidversion_name()}")
        print(f"Version Code: {apk.get_androidversion_code()}")

        # ----------------------------------------------------
        # Permissions
        # ----------------------------------------------------

        permissions = apk.get_permissions()

        if permissions is None:
            permissions = []

        # ----------------------------------------------------
        # Android Components
        # ----------------------------------------------------

        activities = apk.get_activities()

        if activities is None:
            activities = []

        services = apk.get_services()

        if services is None:
            services = []

        receivers = apk.get_receivers()

        if receivers is None:
            receivers = []

        # ----------------------------------------------------
        # Component Counts
        # ----------------------------------------------------

        activity_count = len(activities)
        service_count = len(services)
        receiver_count = len(receivers)

       
        # Count explicitly exported activities, services, and receivers
        from lxml import etree

        manifest_xml = apk.get_android_manifest_xml()
        root = etree.fromstring(
            etree.tostring(manifest_xml)
        )

        android_ns = "{http://schemas.android.com/apk/res/android}"
        exported_component_count = 0

        for component_tag in ("activity", "service", "receiver"):
            for component in root.findall(
                f".//{component_tag}"
            ):
                exported = component.get(
                    android_ns + "exported"
                )

                if exported == "true":
                    exported_component_count += 1

        # ----------------------------------------------------
        # Count Dangerous Permissions
        # ----------------------------------------------------

        dangerous_permission_count = 0

        dangerous_permissions_found = []

        for permission in permissions:

            permission_name = permission.strip()

            if permission_name in DANGEROUS_PERMISSIONS:

                dangerous_permission_count += 1

                dangerous_permissions_found.append(
                    permission_name
                )

        # ----------------------------------------------------
        # Permission Risk Score
        # ----------------------------------------------------

        # Maximum contribution from permissions = 40
        permission_risk = min(
            dangerous_permission_count * 4,
            40
        )

        # ----------------------------------------------------
        # Component Risk
        # ----------------------------------------------------

        # Maximum contribution from exported components = 30
        exported_component_risk = min(
            exported_component_count * 5,
            30
        )

        # ----------------------------------------------------
        # Service Risk
        # ----------------------------------------------------

        # Services can perform background operations.
        # Maximum contribution = 10
        service_risk = min(
            service_count * 2,
            10
        )

        # ----------------------------------------------------
        # Receiver Risk
        # ----------------------------------------------------

        # Receivers can respond to system events.
        # Maximum contribution = 10
        receiver_risk = min(
            receiver_count * 2,
            10
        )

        # ----------------------------------------------------
        # Total Static Risk Score
        # ----------------------------------------------------

        static_risk_score = (
            permission_risk
            + exported_component_risk
            + service_risk
            + receiver_risk
        )

        # Keep score between 0 and 100
        static_risk_score = min(
            static_risk_score,
            100
        )

        # ----------------------------------------------------
        # Risk Level
        # ----------------------------------------------------

        if static_risk_score >= 70:

            risk_level = "HIGH"

        elif static_risk_score >= 40:

            risk_level = "MEDIUM"

        else:

            risk_level = "LOW"

        # ----------------------------------------------------
        # Feature Dictionary
        # ----------------------------------------------------

        features = {

            "package_name":
                apk.get_package(),

            "app_name":
                apk.get_app_name(),

            "version_name":
                apk.get_androidversion_name(),

            "version_code":
                apk.get_androidversion_code(),

            "permission_count":
                len(permissions),

            "dangerous_permission_count":
                dangerous_permission_count,

            "activity_count":
                activity_count,

            "service_count":
                service_count,

            "receiver_count":
                receiver_count,

            "exported_component_count":
                exported_component_count,

            "permission_risk":
                permission_risk,

            "exported_component_risk":
                exported_component_risk,

            "service_risk":
                service_risk,

            "receiver_risk":
                receiver_risk,

            "static_risk_score":
                static_risk_score,

            "risk_level":
                risk_level,

            "permissions":
                ";".join(permissions),

            "dangerous_permissions":
                ";".join(dangerous_permissions_found)
        }

        return features

    except Exception as e:

        print("\nStatic analysis failed:")
        print(e)

        return None


# ============================================================
# RUN ANALYSIS
# ============================================================

features = analyze_apk(APK_PATH)


# ============================================================
# DISPLAY RESULTS
# ============================================================

if features:

    print("\n========================================")
    print("STATIC ANALYSIS COMPLETED SUCCESSFULLY")
    print("========================================\n")

    for key, value in features.items():

        print(f"{key}: {value}")


    # ========================================================
    # SAVE TO CSV
    # ========================================================

    try:

        with open(
            OUTPUT_FILE,
            "w",
            newline="",
            encoding="utf-8"
        ) as csv_file:

            writer = csv.DictWriter(
                csv_file,
                fieldnames=features.keys()
            )

            writer.writeheader()

            writer.writerow(features)

        print("\n========================================")
        print(f"Saved to: {OUTPUT_FILE}")
        print("========================================")

    except Exception as e:

        print("\nCould not save CSV:")
        print(e)

else:

    print("\nNo features were generated.")