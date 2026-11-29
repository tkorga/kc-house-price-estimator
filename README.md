# Class Project 02: Predicting King County House Sale Prices

Tigistu Korga · Final submission

**Live demo:** [kc-house-price-estimator.streamlit.app](https://kc-house-price-estimator.streamlit.app)

Predicts the 2014–15 sale price of a home in King County, Washington (the Seattle area) from its size, quality, age and location.

**Final model:** an equal-weight average of gradient boosting and a neural network.
**Held-out test set (3,235 homes, evaluated once):** MAE $59,607 · RMSE $104,858 · R² 0.917 · MAPE 11.2%. The linear-regression baseline had an MAE of $70,002.

## What's here

| File | What it is |
| --- | --- |
| `KC_House_Price_Regression.ipynb` | The full analysis, midpoint plus Phase 2: preprocessing, models, bias–variance curves, model selection, a chronological check, the test evaluation, and error analysis |
| `kc_model.py` | Shared feature engineering and input validation, used by both the notebook and the demo |
| `app.py` | Interactive demo (Streamlit) |
| `models/final_model.joblib`, `models/meta.json` | The trained final model, plus what the demo needs (zip-code defaults, training ranges, error band) |
| `data/kc_house_data.csv` | The dataset (Kaggle "House Sales in King County, USA", via OpenML 42092) |
| `figures/` | All figures from the notebook, plus demo screenshots in `figures/demo/` |
| `requirements.txt` | Pinned library versions (Python 3.11) |

## Run it

```bash
pip install -r requirements.txt

# Reproduce every result (about 8 minutes). Saves the model used by the demo.
jupyter nbconvert --to notebook --execute KC_House_Price_Regression.ipynb

# Launch the demo in your browser
streamlit run app.py
```

The demo asks for living area, bedrooms, bathrooms, construction grade, zip code and year built. Condition, view, lot size and the other inputs are optional.
- **Bad inputs:** it rejects impossible ones, such as an unknown zip code or more bedrooms than the space allows.
- **Unusual homes:** it warns when a home is outside the training range, or when its two models disagree by more than 25%.
- **Range:** it shows a range in which 8 in 10 test homes sold.

Random seed 42 throughout. The notebook downloads the data from OpenML if `data/kc_house_data.csv` is missing.
