"""Shared feature engineering and input handling for the King County house price model.

The notebook trains with these functions and the Streamlit demo (app.py) predicts with them,
so a home typed into the demo goes through exactly the same transformations as the training data.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# Downtown Seattle and downtown Bellevue (the two main job centers)
SEATTLE = (47.6062, -122.3321)
BELLEVUE = (47.6101, -122.2015)

NUMERIC = ["bedrooms", "bathrooms", "floors", "waterfront", "view", "condition", "grade",
           "lat", "long", "sale_month_idx", "house_age", "renovated", "yrs_since_update",
           "has_basement", "log_sqft_living", "log_sqft_lot", "log_sqft_living15", "log_sqft_lot15",
           "dist_seattle_km", "dist_bellevue_km"]
CATEGORICAL = ["zipcode"]
FEATURES = NUMERIC + CATEGORICAL


def haversine_km(lat, lon, lat0, lon0):
    """Great-circle distance in kilometres."""
    r = np.pi / 180
    a = np.sin((lat - lat0) * r / 2) ** 2 + np.cos(lat * r) * np.cos(lat0 * r) * np.sin((lon - lon0) * r / 2) ** 2
    return 2 * 6371 * np.arcsin(np.sqrt(a))


def engineer(df: pd.DataFrame) -> pd.DataFrame:
    """Add model features to a frame with the original Kaggle columns plus a `sale_date` column."""
    out = df.copy()
    d = pd.to_datetime(out["sale_date"])
    out["sale_month_idx"] = (d.dt.year - 2014) * 12 + d.dt.month - 5  # 0 = May 2014
    out["house_age"] = d.dt.year - out["yr_built"]
    out["renovated"] = (out["yr_renovated"] > 0).astype(int)
    out["yrs_since_update"] = d.dt.year - np.where(out["yr_renovated"] > 0, out["yr_renovated"], out["yr_built"])
    out["has_basement"] = (out["sqft_basement"] > 0).astype(int)
    for c in ["sqft_living", "sqft_lot", "sqft_living15", "sqft_lot15"]:
        out[f"log_{c}"] = np.log(out[c])
    out["zipcode"] = out["zipcode"].astype(str)
    out["dist_seattle_km"] = haversine_km(out["lat"], out["long"], *SEATTLE)
    out["dist_bellevue_km"] = haversine_km(out["lat"], out["long"], *BELLEVUE)
    return out


def build_input(user: dict, meta: dict) -> pd.DataFrame:
    """Turn the demo's inputs into one engineered row.

    The demo asks only for what a buyer would know. Location details (latitude, longitude) and
    neighbourhood averages (sqft_living15, sqft_lot15) come from the zip code's medians in the
    training data, stored in `meta["zip_defaults"]`.
    """
    z = meta["zip_defaults"][str(user["zipcode"])]
    row = {
        "bedrooms": user["bedrooms"], "bathrooms": user["bathrooms"], "floors": user.get("floors", 1.0),
        "waterfront": int(user.get("waterfront", 0)), "view": user.get("view", 0),
        "condition": user.get("condition", 3), "grade": user["grade"],
        "sqft_living": user["sqft_living"], "sqft_lot": user.get("sqft_lot", z["sqft_lot"]),
        "sqft_basement": user.get("sqft_basement", 0),
        "yr_built": user["yr_built"], "yr_renovated": user.get("yr_renovated", 0),
        "zipcode": str(user["zipcode"]), "lat": z["lat"], "long": z["long"],
        "sqft_living15": z["sqft_living15"], "sqft_lot15": z["sqft_lot15"],
        "sale_date": user.get("sale_date", meta["latest_sale_date"]),
    }
    return engineer(pd.DataFrame([row]))[FEATURES]


def validate(user: dict, meta: dict) -> tuple[list[str], list[str]]:
    """Return (errors, warnings). Errors block a prediction; warnings flag extrapolation."""
    errors, warnings = [], []
    if str(user["zipcode"]) not in meta["zip_defaults"]:
        errors.append(f"Zip code {user['zipcode']} is not in King County's training data.")
    if user["sqft_living"] < 250:
        errors.append("Living area must be at least 250 sq ft.")
    if user.get("sqft_basement", 0) >= user["sqft_living"]:
        errors.append("Basement area must be smaller than the total living area.")
    if user.get("yr_renovated", 0) and user["yr_renovated"] < user["yr_built"]:
        errors.append("Renovation year cannot be before the year built.")
    if user["bedrooms"] < 1 or user["bathrooms"] < 0.5:
        errors.append("A home needs at least 1 bedroom and half a bathroom.")
    if user["sqft_living"] / max(user["bedrooms"], 1) < 120:
        errors.append("That many bedrooms does not fit in this living area (under 120 sq ft per bedroom).")
    for key, label in [("sqft_living", "Living area"), ("bedrooms", "Bedrooms"), ("bathrooms", "Bathrooms"),
                       ("grade", "Grade"), ("yr_built", "Year built")]:
        lo, hi = meta["ranges"][key]
        if not lo <= user[key] <= hi:
            warnings.append(f"{label} ({user[key]:,}) is outside the training range ({lo:,}–{hi:,}); "
                            "the estimate is less reliable.")
    return errors, warnings
