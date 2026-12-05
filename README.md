# UFC Fight Outcome Prediction

An ongoing machine-learning project that predicts the probability of Fighter A defeating Fighter B using only information available before the fight.

## Phase 1

Phase 1 uses logistic regression with six matchup-difference features:

- Age
- Height
- Reach
- Previous UFC fights
- Previous UFC win rate
- Days since last UFC fight

Historical features are calculated chronologically before adding the current fight's result, preventing future-data leakage. Draws and no-contests are excluded from the target.

## Results

- Trained on 6,959 older fights and tested on 1,746 newer fights
- Achieved 59.14% accuracy compared with a 50% neutral baseline
- Improved log loss from 0.6931 to 0.6628
- Improved Brier score from 0.2500 to 0.2353
- Produced symmetric probabilities when fighter order was reversed
- Showed generally good calibration, although extreme predictions were somewhat conservative

## Data

Data comes from UFCStats CSV files collected by the [Greco1899 scrape_ufc_stats project](https://github.com/Greco1899/scrape_ufc_stats).

Required files:

- `ufc_fight_results.csv`
- `ufc_event_details.csv`
- `ufc_fight_stats.csv`
- `ufc_fighter_tott.csv`

CSV files and generated datasets are excluded from Git.

## Saved model and predictions

Run `.venv/bin/python train_model.py` to train and write
`artifacts/phase1-v1/pipeline.joblib` and `metadata.json`. Each run replaces
these files. The metadata records feature order and units, dependency versions,
dataset/artifact hashes, chronological split dates, metrics, calibration, and
verification results. Evaluation uses 3,492 orientations of 1,746 distinct test
fights; these are not 3,492 independent fights.

Training also checks saved/reloaded probabilities, the reusable prediction
function, and fighter-order symmetry across the processed dataset. Run focused
prediction checks with `.venv/bin/python -m unittest discover -s tests -v`.

```python
from predict import load_model, predict_matchup

model = load_model()  # Load once and reuse; no training occurs.
result = predict_matchup({
    "AGE_DIFF": 2.0,                    # years, A minus B
    "HEIGHT_DIFF": -1.0,                # inches
    "REACH_DIFF": 3.0,                  # inches
    "PRIOR_FIGHTS_DIFF": 5.0,
    "PRIOR_WIN_RATE_DIFF": 0.2,         # fraction, not percentage points
    "DAYS_SINCE_LAST_FIGHT_DIFF": -90.0,
}, model=model)
print(result)  # fighter_a_probability and fighter_b_probability
```

These example differences are illustrative, not a real matchup. All six keys
are required; use `None` or `NaN` for unknown values, which the saved imputer
handles. Fighter-name/ID lookup and feature generation for new matchups are not
implemented yet. Only load trusted joblib files, with the library versions
recorded in the metadata.

## Phase 2 Plan

- Perform detailed error analysis
- Add leakage-safe historical striking, takedown, and control statistics
- Explore recency-weighted performance and opponent strength
- Compare logistic regression with tree-based models
- Improve probability calibration
- Build a reusable pipeline for predicting new matchups

