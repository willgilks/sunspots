# Import standard libraries for FTP downloads, tar extraction, regex parsing, and dates
import ftplib
import io
import os
import re
import tarfile
from datetime import datetime

import joblib
import pandas as pd

# Import scikit-learn tools for preprocessing, model training, calibration, and evaluation
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import brier_score_loss, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

# NOAA SWPC FTP server hosting historical warehouse archives
FTP_HOST = "ftp.swpc.noaa.gov"


def fetch_tar_from_ftp(ftp: ftplib.FTP, remote_path: str) -> bytes:
    """Downloads a binary .tar.gz archive from NOAA's FTP server into memory."""
    buffer = io.BytesIO()
    ftp.retrbinary(f"RETR {remote_path}", buffer.write)
    buffer.seek(0)
    return buffer.read()


def download_and_parse_year(year: int):
    """Downloads and parses a full year of NOAA SRS (sunspots) and events (flares) archives."""
    print(f"Connecting to NOAA FTP warehouse for {year} archives...")
    srs_records = []
    flare_records = []

    # Connect anonymously to NOAA's FTP archive and locate the yearly .tar.gz bundles
    with ftplib.FTP(FTP_HOST, timeout=30) as ftp:
        ftp.login()
        warehouse_dir = f"/pub/warehouse/{year}"
        files = ftp.nlst(warehouse_dir)

        srs_tar_path = next((f for f in files if f.endswith("SRS.tar.gz")), None)
        evt_tar_path = next((f for f in files if f.endswith("events.tar.gz")), None)

        if not srs_tar_path or not evt_tar_path:
            raise FileNotFoundError(
                f"Could not find SRS/events .tar.gz archives in {warehouse_dir}"
            )

        print(
            f"Downloading {os.path.basename(srs_tar_path)} and {os.path.basename(evt_tar_path)}..."
        )
        srs_bytes = fetch_tar_from_ftp(ftp, srs_tar_path)
        evt_bytes = fetch_tar_from_ftp(ftp, evt_tar_path)

    # 1. Extract and parse every daily Solar Region Summary (SRS) text file in memory
    with tarfile.open(fileobj=io.BytesIO(srs_bytes), mode="r:gz") as tar:
        for member in tar.getmembers():
            filename = os.path.basename(member.name)
            if not member.isfile() or not filename.endswith("SRS.txt"):
                continue

            # Parse observation date from the leading YYYYMMDD in the filename
            obs_date = datetime.strptime(filename[:8], "%Y%m%d").date()
            text = tar.extractfile(member).read().decode("utf-8", errors="ignore")

            in_region_section = False
            for line in text.splitlines():
                # Section "I." lists active sunspot regions; stop when Section "IA." or "II." begins
                if line.startswith("I."):
                    in_region_section = True
                    continue
                if line.startswith(("IA.", "II.")):
                    in_region_section = False

                # Extract region ID, area, McIntosh spot class, spot count, and magnetic class
                if in_region_section and re.match(r"^\d{4}\s+", line.strip()):
                    parts = line.split()
                    if len(parts) >= 8:
                        srs_records.append(
                            {
                                "date": obs_date,
                                "region": int(parts[0]),
                                "area": float(parts[3]),
                                "spot_class": parts[4],
                                "number_spots": float(parts[6]),
                                "mag_class": parts[7],
                            }
                        )

    # 2. Extract and parse every daily Solar Events report (recorded X-ray flares) in memory
    with tarfile.open(fileobj=io.BytesIO(evt_bytes), mode="r:gz") as tar:
        for member in tar.getmembers():
            filename = os.path.basename(member.name)
            if not member.isfile() or not filename.endswith("events.txt"):
                continue

            flare_date = datetime.strptime(filename[:8], "%Y%m%d").date()
            text = tar.extractfile(member).read().decode("utf-8", errors="ignore")

            for line in text.splitlines():
                # Filter for X-ray flare events ("XRA") and capture flare class + source region
                if "XRA" in line:
                    flare_match = re.search(r"\b([CMX])\d+\.\d+\b", line)
                    reg_match = re.search(r"\b(\d{4})\s*$", line.strip())
                    if flare_match and reg_match:
                        flare_records.append(
                            {
                                "flare_date": flare_date,
                                "region": int(reg_match.group(1)),
                                "flare_class": flare_match.group(1),
                            }
                        )

    return pd.DataFrame(srs_records), pd.DataFrame(flare_records)


def build_training_dataset(years=(2024,)):
    # Download and combine sunspot and flare records across all requested years
    all_srs, all_flares = [], []
    for y in years:
        srs_df, evt_df = download_and_parse_year(y)
        all_srs.append(srs_df)
        all_flares.append(evt_df)

    srs = pd.concat(all_srs, ignore_index=True)
    flares = pd.concat(all_flares, ignore_index=True)

    # Guard against empty downloads before filtering columns
    if srs.empty or flares.empty:
        raise RuntimeError(
            "No records parsed from NOAA archives; check FTP connectivity."
        )

    # Filter to major flares (M or X class) and shift their date back 1 day
    # This aligns day T's sunspot features with whether a flare erupted on day T+1
    major_flares = flares[flares["flare_class"].isin(["M", "X"])].copy()
    major_flares["target_date"] = (
        pd.to_datetime(major_flares["flare_date"]) - pd.Timedelta(days=1)
    ).dt.date
    major_flares["major_flare_next_24h"] = 1

    # Deduplicate so multiple flares from the same region on the same day count as a single positive target
    targets = major_flares[
        ["target_date", "region", "major_flare_next_24h"]
    ].drop_duplicates()

    # Merge sunspot observations with next-day flare outcomes (filling non-flare days with 0)
    dataset = srs.merge(
        targets,
        left_on=["date", "region"],
        right_on=["target_date", "region"],
        how="left",
    )
    dataset["major_flare_next_24h"] = (
        dataset["major_flare_next_24h"].fillna(0).astype(int)
    )
    return dataset


def train_and_save_model():
    # Build the labeled dataset from NOAA's 2024 solar cycle peak archives
    df = build_training_dataset(years=(2024,))
    print(f"Total region-days collected: {len(df)}")
    print(f"Positive M/X flare next-24h cases: {df['major_flare_next_24h'].sum()}")

    # Select input features (X) and the binary next-day flare target (y)
    features = ["mag_class", "spot_class", "area", "number_spots"]
    X = df[features].copy()
    y = df["major_flare_next_24h"]

    # Standardize magnetic class capitalization (e.g., "BETA-GAMMA" -> "Beta-Gamma") to match live JSON
    X["mag_class"] = X["mag_class"].str.title()

    # Encode text categories into binary columns while passing numeric columns through unchanged
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore"),
                ["mag_class", "spot_class"],
            ),
            ("num", "passthrough", ["area", "number_spots"]),
        ]
    )

    # Configure a Random Forest classifier with shallow trees to prevent overfitting
    base_rf = RandomForestClassifier(
        n_estimators=200,
        max_depth=6,
        min_samples_leaf=10,
        random_state=42,
    )

    # Wrap the classifier in isotonic calibration so output probabilities reflect true historical percentages
    calibrated_clf = Pipeline(
        steps=[
            ("prep", preprocessor),
            (
                "model",
                CalibratedClassifierCV(estimator=base_rf, method="isotonic", cv=5),
            ),
        ]
    )

    # Split data into 80% training and 20% testing sets while preserving the flare ratio
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    calibrated_clf.fit(X_train, y_train)

    # Evaluate discrimination (ROC-AUC) and probability accuracy (Brier Score) on unseen test data
    probs = calibrated_clf.predict_proba(X_test)[:, 1]
    print("\nCalibrated Model Evaluation on Held-Out Test Set:")
    print(
        f"ROC-AUC Score: {roc_auc_score(y_test, probs):.3f} (higher is better, max 1.0)"
    )
    print(
        f"Brier Score:   {brier_score_loss(y_test, probs):.4f} (lower is better, min 0.0)"
    )
    print(
        f"Mean Predicted Prob: {probs.mean() * 100:.1f}% vs Actual Rate: {y_test.mean() * 100:.1f}%"
    )

    # Save the complete preprocessing + calibrated model pipeline to disk for Shiny to load
    joblib.dump(calibrated_clf, "flare_model.joblib")
    print("\nSaved calibrated model to flare_model.joblib!")


if __name__ == "__main__":
    train_and_save_model()
