import os
import joblib
import numpy as np
import pandas as pd
import requests

HOST = ".".join(["services", "swpc", "noaa", "gov"])
MODEL_PATH = "flare_model.joblib"

# Load the trained scikit-learn pipeline once when imported
FLARE_MODEL = joblib.load(MODEL_PATH) if os.path.exists(MODEL_PATH) else None


def flux_to_flare_label(flux: float) -> str:
    """Converts raw W/m² X-ray flux into standard GOES notation (e.g., C2.4, M1.5)."""
    if pd.isna(flux) or flux <= 0:
        return "N/A"
    thresholds = [(1e-4, "X"), (1e-5, "M"), (1e-6, "C"), (1e-7, "B"), (1e-8, "A")]
    for thresh, letter in thresholds:
        if flux >= thresh:
            return f"{letter}{flux / thresh:.1f}"
    return f"A{flux / 1e-8:.1f}"


def risk_tier(prob: float) -> str:
    """Translates a 24h M/X flare probability (%) into a plain-English risk tier."""
    if pd.isna(prob):
        return "Unknown"
    if prob >= 40:
        return "🔴 High"
    if prob >= 20:
        return "🟠 Elevated"
    if prob >= 8:
        return "🟡 Moderate"
    return "🟢 Low"


def get_sunspot_and_risk_data() -> pd.DataFrame:
    """Fetches live NOAA active regions, runs ML predictions, and formats columns cleanly."""
    url = f"https://{HOST}/json/solar_regions.json"
    resp = requests.get(url, timeout=10)
    resp.raise_for_status()

    df = pd.DataFrame(resp.json())
    latest = df.sort_values("observed_date").groupby("region").last().reset_index()

    latest["mag_class"] = (
        latest["mag_class"].fillna("Alpha").astype(str).str.title()
        if "mag_class" in latest.columns
        else "Alpha"
    )
    latest["spot_class"] = (
        latest["spot_class"].fillna("AXX").astype(str)
        if "spot_class" in latest.columns
        else "AXX"
    )
    latest["area"] = pd.to_numeric(
        latest["area"] if "area" in latest.columns else 0, errors="coerce"
    ).fillna(0)
    latest["number_spots"] = pd.to_numeric(
        latest["number_spots"] if "number_spots" in latest.columns else 0,
        errors="coerce",
    ).fillna(0)

    if FLARE_MODEL is not None and not latest.empty:
        X_live = latest[["mag_class", "spot_class", "area", "number_spots"]]
        probs = FLARE_MODEL.predict_proba(X_live)[:, 1] * 100
        latest["ml_prob"] = probs.round(1)
    else:
        latest["ml_prob"] = np.nan

    latest["Risk Level"] = latest["ml_prob"].apply(risk_tier)
    latest = latest.sort_values("ml_prob", ascending=False)

    rename_map = {
        "region": "Region ID",
        "Risk Level": "Risk Level",
        "ml_prob": "ML M/X Risk (%)",
        "m_flare_probability": "NOAA M-Class (%)",
        "x_flare_probability": "NOAA X-Class (%)",
        "mag_class": "Magnetic Class",
        "spot_class": "Spot Class",
        "area": "Area (MH)",
        "number_spots": "Sunspots",
    }
    available = [c for c in rename_map.keys() if c in latest.columns]
    return latest[available].rename(columns=rename_map)


def get_xray_flux() -> pd.DataFrame:
    """Fetches 24-hour GOES soft X-ray flux (0.1–0.8 nm)."""
    url = f"https://{HOST}/json/goes/primary/xrays-1-day.json"
    resp = requests.get(url, timeout=10)
    resp.raise_for_status()

    df = pd.DataFrame(resp.json())
    long_band = df[df["energy"] == "0.1-0.8nm"].copy()
    long_band["time_tag"] = pd.to_datetime(long_band["time_tag"])
    return long_band[long_band["flux"] > 0].sort_values("time_tag")
