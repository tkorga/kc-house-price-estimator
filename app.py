"""King County house price estimator: interactive demo for Class Project 02.

Run from this folder:   streamlit run app.py
Needs models/final_model.joblib and models/meta.json, which the notebook writes in Section 13.
"""
import json
import sys
from datetime import date
from pathlib import Path

import joblib
import numpy as np
import streamlit as st

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))  # find kc_model.py however the app is launched
import kc_model as K  # noqa: E402
st.set_page_config(page_title="King County House Price Estimator", page_icon="🏠", layout="centered")


@st.cache_resource
def load():
    model = joblib.load(HERE / "models" / "final_model.joblib")
    meta = json.loads((HERE / "models" / "meta.json").read_text())
    return model, meta


try:
    model, meta = load()
except FileNotFoundError:
    st.error("Model files not found. Run the notebook first (Section 13 saves models/final_model.joblib).")
    st.stop()

zips = sorted(meta["zip_defaults"])
tm = meta["test_metrics"]

st.title("King County house price estimator")
st.caption(
    "Estimates a 2014–15 sale price from a home's size, quality, age and zip code. "
    f"Final model: average of gradient boosting and a neural network. On 3,235 held-out test homes it was off by "
    f"\\${tm['MAE ($)']:,.0f} on average (R² {tm['R2']:.3f})."
)

with st.form("home"):
    st.subheader("The home")
    c1, c2 = st.columns(2)
    sqft_living = c1.number_input("Living area (sq ft)", min_value=100, max_value=15000, value=1900, step=50)
    zipcode = c2.selectbox("Zip code", zips, index=zips.index("98115") if "98115" in zips else 0,
                           help="King County zip codes seen in training. Location is filled in from the zip code.")
    bedrooms = c1.number_input("Bedrooms", min_value=1, max_value=12, value=3, step=1)
    bathrooms = c2.number_input("Bathrooms", min_value=0.5, max_value=8.0, value=2.0, step=0.25,
                                help="0.5 = toilet + sink, 0.75 = adds a shower, 1 = full bath")
    grade = c1.slider("Construction grade (King County scale)", 1, 13, 7,
                      help="1–3 falls short of building code, 7 is average, 11–13 is custom high-end construction.")
    yr_built = c2.number_input("Year built", min_value=1850, max_value=2015, value=1975, step=1)

    with st.expander("More details (optional)"):
        d1, d2 = st.columns(2)
        condition = d1.slider("Condition (1 poor – 5 very good)", 1, 5, 3)
        view = d2.slider("View quality (0 none – 4 excellent)", 0, 4, 0)
        floors = d1.selectbox("Floors", [1.0, 1.5, 2.0, 2.5, 3.0, 3.5], index=0)
        waterfront = d2.checkbox("Waterfront")
        sqft_basement = d1.number_input("Basement area (sq ft, part of living area)", 0, 5000, 0, step=50)
        default_lot = int(meta["zip_defaults"][zipcode]["sqft_lot"])
        sqft_lot = d2.number_input("Lot size (sq ft)", 500, 1_000_000, default_lot, step=250,
                                   help="Defaults to the zip code's median lot.")
        renovated = d1.checkbox("Renovated")
        yr_renovated = d2.number_input("Year renovated", 1900, 2015, 2005, step=1, disabled=not renovated)
        sale_date = st.date_input("Sale date", date.fromisoformat(meta["latest_sale_date"]),
                                  min_value=date(2014, 5, 1), max_value=date(2015, 5, 31),
                                  help="The model only knows the May 2014–May 2015 market.")

    submitted = st.form_submit_button("Estimate price", type="primary", use_container_width=True)

if submitted:
    user = dict(sqft_living=int(sqft_living), bedrooms=int(bedrooms), bathrooms=float(bathrooms), grade=int(grade),
                zipcode=zipcode, yr_built=int(yr_built), condition=int(condition), view=int(view),
                floors=float(floors), waterfront=int(waterfront), sqft_basement=int(sqft_basement),
                sqft_lot=int(sqft_lot), yr_renovated=int(yr_renovated) if renovated else 0,
                sale_date=sale_date.isoformat())
    errors, warnings = K.validate(user, meta)
    if errors:
        for e in errors:
            st.error(e)
        st.stop()

    X = K.build_input(user, meta)
    log_parts = {name: float(est.predict(X)[0]) for name, est in model.named_estimators_.items()}
    estimate = float(np.exp(model.predict(X)[0]))
    lo, hi = (estimate * r for r in meta["interval_ratio"])

    st.divider()
    st.metric("Estimated sale price (2014–15 dollars)", f"${estimate:,.0f}")
    st.write(f"**Likely range: \\${lo:,.0f} – \\${hi:,.0f}.** On the test set, 8 in 10 homes sold within this band "
             "around their estimate.")
    for w in warnings:
        st.warning(w)
    gap = abs(log_parts["gb"] - log_parts["nn"])
    if gap > np.log(1.25):  # the two models differ by more than 25%
        st.warning(f"The two models disagree by {np.exp(gap) - 1:.0%}. This usually means the home is unlike most "
                   "training homes (trees cannot extrapolate past prices they have seen; the network can overshoot), "
                   "so treat this estimate with extra caution.")

    z = meta["zip_defaults"][zipcode]
    c1, c2, c3 = st.columns(3)
    c1.metric("Gradient boosting", f"${np.exp(log_parts['gb']):,.0f}")
    c2.metric("Neural network", f"${np.exp(log_parts['nn']):,.0f}")
    c3.metric(f"Median sale in {zipcode}", f"${z['median_price']:,.0f}", help=f"{z['homes']} training sales")
    st.caption("The estimate is the average of the two models' log-price predictions. "
               "Location (latitude/longitude) and neighbors' home sizes are filled in from the zip code's medians.")

st.divider()
with st.expander("About this model"):
    st.write("Class Project 02 · Tigistu Korga")
    st.write(f"Test set (3,235 homes): MAE \\${tm['MAE ($)']:,.0f} · RMSE \\${tm['RMSE ($)']:,.0f} · "
             f"R² {tm['R2']:.3f} · MAPE {tm['MAPE (%)']:.1f}%")
    st.write("**Not an appraisal.** Prices are from 2014–15, and the model tends to over-value cheap homes and "
             "under-value expensive ones.")
