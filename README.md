# UFC Fight Outcome Prediction

An ongoing machine-learning project that predicts the probability of Fighter A defeating Fighter B using only information available before the fight.

## Current release · Phase 7.1–7.8

FastAPI now serves **phase7-v1**, a calibrated logistic regression using 48
pre-fight differences. Follow [FastAPI setup](#fastapi-backend) and
[React setup](#react-frontend) to run the app locally. The original
six-input Python CLI remains available for legacy experiments.

| Sample | Distinct bouts | Accuracy | Log loss | Brier | ROC AUC |
|---|---:|---:|---:|---:|---:|
| Walk-forward selection, 2019–2025 | 3,485 | 62.84% | 0.64662 | 0.22761 | 0.67196 |
| Frozen model, Jan 24–Dec 12, 2026 | 521 | 63.92% | 0.63904 | 0.22324 | 0.69228 |

The model scored 333 of 521 decisive fights correctly. The win-rate-only
comparison scored 59.98% on the same sample. This is a chronological
holdout for Phase 7. Some 2026 results appeared in earlier Phase 1
metrics. Reserve future events for a prospective evaluation. The API
requires at least one decisive fight per fighter, while the evaluation
includes debutants. These results do not measure betting odds performance.

### Selection and release

1. [Selection](training/final_selection.py) tested six regularization
   strengths on A03. Each year used earlier out-of-fold predictions
   starting in 2016 to choose C and fit a positive logit multiplier.
   Calibration reduced pooled log loss from 0.64738 to 0.64662 without
   changing predicted winners. This selection exercise differs from
   the earlier 62.90% A03 run, which borrowed T01's annual settings.
2. The [frozen selection](artifacts/phase7-selection/selection.json) uses
   C = 0.01 and a multiplier of 0.9629265591. The [release runner](training/final_model.py)
   fits 8,353 decisive fights through December 2025, mirroring each matchup
   only after the split. It incorporates the multiplier in both coefficients
   and intercept, so apply the saved pipeline only once.
3. [Release metadata](artifacts/phase7-v1/metadata.json) records the feature
   order, smoothing priors, dates, hashes and evaluation. The [holdout file](artifacts/phase7-v1/predictions.csv)
   contains one row per fight with both orientations. Earlier test-year
   fights inform later snapshots. Model weights and population smoothing
   priors stay frozen. Weekly ingestion refreshes data only.

To reproduce the original release in a separate workspace with the matching
database and Phase 6.7 inputs, run the following before generating the
release directory. The final runner refuses to overwrite an existing release.

```bash
scripts/python-training -m training.final_selection
scripts/python-training -m training.final_model
```

### Understanding the prediction

The comparison shows recorded rates alongside opponent-adjusted statistics.
The predictor smooths sparse rates toward training estimates. It imputes
missing differences with training medians, standardizes the result and
multiplies each value by its fitted coefficient. Adding all 48 signed
contributions and the intercept produces the log odds for the red corner.
Applying the logistic function gives the calibrated model probability. These
contributions describe the model, not causal effects. The UI shows up to
three leading observed factors for each fighter. The API includes all
terms and marks imputed inputs.

### Phase 7.8 · Hypothetical weight differences

Each catalog refresh finds the latest **standard division** before the
snapshot date, skipping catchweight, openweight and unrecognized labels.
Different standard divisions on the latest qualifying date make the class
unknown. Fighter details include `weight_class` and `weight_class_date`.
These are historical bout labels, not current measurements.

For fighters on the same division ladder separated by at least two steps,
[the simulator](weight_adjustment.py) adds a signed shift to fighter A's
calibrated log odds. For an absolute gap of two or more, let `s = gap − 1`.
The magnitude is `2 × s² / (9 + s²)`, with the sign favoring the heavier
division. The shift approaches two log-odds units as the gap grows. An even matchup becomes 55.0%
for the heavier fighter at two divisions and 78.2% at five. Same or adjacent
divisions, unknown classes and different ladders retain the model estimate.

- `fighter_a_probability` and `fighter_b_probability` contain the final estimates.
- `model_fighter_a_probability` and `model_fighter_b_probability` preserve
  the original probabilities from the frozen pipeline.
- `weight_adjustment` records whether the rule applied, why, the signed
  gap (positive when A is heavier), threshold, strength and log-odds shift.
- `explanation` describes only the 48 fitted inputs. Add the separate shift
  to the sum of the terms and intercept before applying the logistic function.

The rule is a manual assumption. [The division study](docs/weight-class-analysis.md)
found no comparable gaps of four or more steps. Model scores above and in
the metrics page exclude this adjustment. The six-input offline CLI is unchanged.

## Phase 1

Phase 1 uses logistic regression with six matchup-difference features:

- Age
- Height
- Reach
- Previous UFC fights
- Previous UFC win rate
- Days since last UFC fight

Historical features are calculated chronologically before adding the current fight's result, preventing future-data leakage. Draws and no-contests are excluded from the target.

## Phase 1 results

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

The four raw exports and processed training fixtures are excluded from Git.
Place the CSVs under `data/` for legacy tests and offline training. The
versioned experiment reports under `artifacts/` are tracked separately.

## Legacy saved model and predictions

Run `.venv/bin/python train_model.py --legacy-csv` to rebuild the original serving model and write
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
handles. Fighter-name/ID lookup and feature generation for new matchups are
available through `fighters.py` as described below. Only load trusted joblib
files, with the library versions recorded in the metadata.

## Predict using real fighters

Build the catalog from the local source CSVs, then search or predict:

```bash
.venv/bin/python fighters.py build
.venv/bin/python fighters.py search "Bruno Silva"
.venv/bin/python fighters.py predict "Jon Jones" "Daniel Cormier"
```

The build reuses the existing name corrections and profile selection rules.
It writes `data/processed/fighter_snapshots.json` (generated, excluded from Git),
including source hashes, coverage dates, and a report of excluded identities.
The current source files produce 2,743 selectable profiles, of which 2,736 have
at least one decisive recorded fight. Six unmatched names (seven appearances)
are reported and excluded from selection; their opponents retain those results.

Each fighter has a stable ID from their UFCStats profile URL. Predictions accept
an ID or an exact name/label. Ambiguous names such as Bruno Silva require an ID
or the distinct label returned by search. Unknown names, identical fighters,
and fighters with no decisive recorded history are rejected.

```python
from fighters import FighterPredictor

predictor = FighterPredictor()  # Load snapshots and model once.
matches = predictor.search("Jones")
result = predictor.predict("Jon Jones", "Daniel Cormier")
```

The output contains both probabilities, the six input differences, side-by-side
profile/history statistics, missing-data flags, model version, and coverage dates.
Predictions read precomputed snapshots rather than scanning fight history.

Snapshots use all appearances strictly before `feature_as_of`. With the current
files this is August 30, 2026, using data through August 29, 2026. The last recorded
result is included; draws and no-contests affect inactivity but not decisive
records. Age uses the snapshot date. Unknown physical attributes use the saved
model's imputer and are flagged.

These are hypothetical historical-snapshot estimates, not current or scheduled
fight forecasts. The catalog does not filter active/retired fighters or enforce
weight-class matching. Stats describe recorded source history, not full career
records. The expanded API also supplies striking and grappling comparisons.

`inspect_data.prepare_data()` now returns cleaned tables without writing files
or printing by default. Running `inspect_data.py` directly still generates the
original training CSV. `features.build_daily_history()` is shared by historical
dataset preparation and snapshot generation. Tests check the refactor against
the existing CSV, historical feature parity, cutoff isolation, latest-result
inclusion, duplicate-name handling, missing profiles, and swapped predictions.

## FastAPI backend

From a fresh checkout, create a Python 3.12 environment and install the runtime dependencies:

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt
```

The API requires PostgreSQL, the saved pipeline and its matching
`metadata.json`. Follow the local PostgreSQL setup below to configure
`.env`. For a fresh database with the four CSV exports available, run

```bash
docker compose up -d --wait db
.venv/bin/alembic upgrade head
.venv/bin/python -m ingestion.run
.venv/bin/python -m snapshots.run
.venv/bin/python -m database.expanded_snapshots
```

For the first import, use the four exports from one source revision. The
weekly updater checks for new gaps against existing history and can reject
historical gaps if run against an empty database.

For an already populated database, start Docker and run
`docker compose up -d --wait db`. Run the expanded snapshot command above
if v2 snapshots are missing. Use the matching pipeline and metadata from
`artifacts/phase7-v1/`. The offline fighter CLI uses the legacy JSON catalog.

Start the local server:

```bash
.venv/bin/python -m uvicorn api:app --reload
```

Open http://127.0.0.1:8000/docs for interactive endpoint documentation. Use
`GET /api/v1/fighters` to search, then copy the returned IDs into
`POST /api/v1/predictions`. For example:

```json
{
  "fighter_a_id": "07f72a2a7591b409",
  "fighter_b_id": "d967f0128c323de6"
}
```

These IDs select Jon Jones and Daniel Cormier for a hypothetical snapshot
comparison. The API accepts IDs only; the Python/CLI interface also accepts names.

Endpoints:

- `GET /api/v1/health`: readiness, model version, and snapshot dates.
- `GET /api/v1/fighters?query=Jones&limit=20`: matching fighter summaries
  (maximum 100 results; an empty query returns the first alphabetical results).
- `GET /api/v1/fighters/{id}`: fighter details and comparison statistics.
- `POST /api/v1/predictions`: both probabilities, fighter statistics, 48
  differences, original model estimates, manual adjustment details, signed
  explanation terms, missing-data flags, cutoff dates and evaluation URL.
- `GET /api/v1/models/current`: measured evaluation, split dates, feature order,
  dependency versions, and saved-model verification results.

At startup each FastAPI worker checks the saved model and metadata, then
loads the current feature version for the day after the latest recorded bout.
A read-only, repeatable-read transaction retrieves v2 snapshots and round
statistics. The worker verifies raw career totals, computes the eight
opponent adjustments and builds the in-memory catalog with saved priors.
If the database is unavailable or the batch is incomplete, startup fails.
The server closes its database connections once it has loaded the catalog.

Search, details, predictions and health checks use memory only. Health reports
the loaded snapshot dates. Each worker checks PostgreSQL for a newly published
GitHub update every 60 seconds in the background. It validates the new catalog
before swapping it into memory and keeps the existing catalog if refresh fails.
Requests never query PostgreSQL. Restart workers after a manual, separate
snapshot rebuild. The trained model stays unchanged.

Errors return `detail.code` and `detail.message`: unknown IDs use 404; invalid
requests, identical fighters, and insufficient history use 422. Readiness returns
503 if resources are not loaded. Missing statistics appear as JSON `null` with
data-quality flags. Matchups remain hypothetical: active status and weight-class
restrictions are not enforced.

Local React origins `http://localhost:5173` and `http://127.0.0.1:5173` are allowed
by default. Set `CORS_ORIGINS` to a comma-separated list of exact origins for
another environment (or empty to disable cross-origin access). The local frontend uses a Vite proxy.

For a clean test workspace, put the four original exports in `data/` and
generate the legacy fixtures once before running the Python suite. The two
generation commands overwrite the local processed CSV and JSON. Keep existing
reference files when checking a refactor. Some tests use counts from the
original export, so newer downloads can produce different results.

```bash
.venv/bin/python -m pip install -r requirements-dev.txt
.venv/bin/python inspect_data.py
.venv/bin/python fighters.py build
.venv/bin/python -m unittest discover -s tests -v
```

API tests cover Python/HTTP prediction parity, startup validation, resource reuse,
search/details, swapped fighters, input errors, missing data, CORS, and docs.

## React frontend

Octagon Analytics is a local React and TypeScript app. Start FastAPI as above,
then run the following in a second terminal (tested with Node 20.19.2 and npm 11.6).

```bash
cd frontend
npm ci
npm run dev
```

Open http://localhost:5173 and select two fighters or try the Makhachev vs. Garry
example. Both flows use the real API. The Model performance page is at /metrics.
If port 8000 is already serving this API, reuse it. For another backend address,
copy .env.example to .env.local inside frontend and set API_TARGET before starting
Vite. The browser uses relative /api/v1 requests. Production hosting will need
an /api proxy and a fallback to index.html for client-side routes.

### Performance report

The dashboard loads [a frozen report](frontend/src/performance.json) alongside
the API's current model metrics. Regenerate it from the repository root with
`scripts/python-training -m training.performance_report` using the matching
PostgreSQL snapshots and frozen artifacts. Rebuild the frontend after changing
the report. Weekly ingestion does not rewrite historical evaluation results.

The generator verifies release hashes, outcomes, dates and prediction parity.
It computes permutation importance using 20 shuffles per input on 521 distinct
test bouts. Each annual benchmark uses smoothed win rates with priors fitted
before that year. Exact 50/50 calls earn half credit. The 70% confidence filter
covers 132 of 521 fights, with 100 correct. This retrospective subset does
not estimate performance on all matchups.

### Testing the frontend

Run these from frontend with the prepared backend files in place.

```bash
npm test
npm run build
npx playwright install chromium --only-shell
npm run test:e2e
```

Vitest covers formatting, missing values, search interactions and stale responses.
Playwright starts isolated Vite and FastAPI processes on ports 5187 and 8137
using the repository's .venv/bin/python and the populated local PostgreSQL database. It compares displayed probabilities to
the HTTP response, checks reversed matchups, navigation, error recovery and horizontal fit,
and writes search, result and metrics screenshots under test-results/.
The viewport checks cover 320×568, 375×667, 390×844, 430×932, 768×1024,
1280×720, 1366×768, 1440×900, 1920×1080 and 2560×1440.
Touch input is emulated for widths up to 768 pixels.
For the production build matrix, install desktop Chrome and run
`npx playwright install firefox webkit`, then `npm run build` and
`CROSS_BROWSER=1 npm run test:e2e`. This uses the preview server and
checks all three engines. Viewport emulation does not cover real devices.

### UI assumptions and scope

- Red is fighter A and blue is fighter B. Changing either fighter clears the prediction.
- Ages are completed years, heights are feet/inches, and probabilities are
  rounded to one decimal place. Comparison bars show relative magnitude,
  with each row scaled to its larger value. Larger does not imply better.
- Missing values display as a dash. Fighters without decisive history are
  disabled. No photos, active-roster filters or weight restrictions are assumed.
- The API supplies the snapshot date, model version and feature count.
  Expand striking, grappling, experience and form, finishing,
  opponent-adjusted performance and Elo ratings to compare additional stats.
- Training and test bar lengths reflect distinct fight counts. Metrics come
  from the saved evaluation. Example IDs assume the existing UFCStats catalog.
- This is local development only. No model changes, hosting, CI or load tests
  are included in the frontend work.

## Before public deployment

See the [pre-deployment audit](docs/production-readiness.md) for the local
baseline and remaining hosting checks. Set `POSTGRES_HOST` and `POSTGRES_PORT`
for the actual database endpoint. Leave `POSTGRES_SSLMODE` blank to inherit
the driver's settings locally. For a hosted server, configure `verify-full`
and the trusted CA according to the database provider. Set the API credentials
separately from migration and ingestion credentials. The Compose account has
administrative privileges and is for local setup and disposable tests only.

## Local PostgreSQL setup

The database runs in Docker. The initial
migration creates empty tables and does not import the CSVs.

On a fresh checkout, install the Python requirements in your virtual environment.
If there is no root `.env`, copy `.env.example` to `.env` and fill in
`POSTGRES_PASSWORD` with a unique local password before the first start.
Keep this file private. Changing it later does not reset a password stored in
an existing PostgreSQL volume.

From the project root with Docker running, use the following commands.

```bash
.venv/bin/python -m pip install -r requirements.txt
docker compose up -d --wait db
.venv/bin/alembic upgrade head
.venv/bin/python -m database.connection
.venv/bin/alembic check
```

PostgreSQL 17 listens on `127.0.0.1:55432`. Change `POSTGRES_PORT` in
`.env` if needed. Use `docker compose stop db` to stop the service.
The named volume keeps data across restarts.

### Database structure

- `fighters`, `events`, and `bouts` store identities and fight outcomes.
- `bout_fighters` stores two rows per bout, one per fighter. Insert the bout
  and both rows in one transaction. PostgreSQL checks their results at commit.
- `round_stats` stores one row per participant per round.
- `feature_snapshots` stores versioned pre-fight data. The last included date
  must precede the snapshot date. Prior fight counts include decisive bouts only.
- `model_versions` and `model_evaluations` track saved models and test metrics.
- `import_runs` and `import_errors` track data loads and rejected rows.

Use Alembic to create the schema. The migration includes PostgreSQL triggers
that SQLAlchemy's table creation alone would omit.

### Database tests

With the local database running and the legacy test fixtures prepared above,
install the optional training packages for CatBoost and XGBoost coverage and
run the full suite from the project root.

```bash
.venv/bin/python -m pip install -r requirements-training.txt
RUN_DB_TESTS=1 scripts/python-training -m unittest discover -s tests
```

The integration tests create a randomly named test database, exercise migrations
and constraints, then drop that test database. The local Compose user has the
required database creation permission. Without `RUN_DB_TESTS=1`, these tests skip.

## Historical PostgreSQL import

After applying the migrations, run the following from the project root.

```bash
.venv/bin/python -m ingestion.run
```

The command reads the four UFC CSVs under `data/`. It shares event corrections,
fighter matching and appearance preparation with `inspect_data.py`. It keeps the
full roster in PostgreSQL and uses the matched profiles to identify participants.
The training export is unchanged.

Each run records source hashes and insert, update and rejection counts in
`import_runs`. Repeating a successful import with the same inputs leaves history
unchanged and creates a new audit record with its own rejection log. Absent rows
are never deleted. Conflicting duplicates or database errors roll back all history
changes and mark the run failed. Correcting participant identities or swapping
sides on existing bouts can require manual reconciliation.

### Historical corrections

Edit `ingestion/corrections.json` to add event or fighter aliases, select a
profile URL for a duplicate name, supply missing events, or distinguish
same-name fighters by division. Use the exact weight class labels from the
results CSV. Each name and division combination must identify one profile.
Missing events are added only when the source lacks their URL. The cleaning
and import commands read the file at startup. Rerun the relevant command
after editing it.

### Original training CSV snapshot

| Table | Rows |
| --- | ---: |
| fighters | 4,614 |
| events | 787 |
| bouts | 8,853 |
| bout_fighters | 17,706 |
| round_stats | 41,572 |

The event count includes the existing Road to UFC 4.6 correction. The importer
collapses 25 duplicate results and 116 identical round records after matching
event aliases. These duplicates do not count as rejected rows.

The current import logs 93 exclusions. Six unmatched fighters account for seven
excluded bouts and 40 associated stats rows. Another 42 rows contain no round
data. Four rows cannot distinguish the two Sakuraba–Silveira bouts at UFC
Ultimate Japan because the stats CSV has no bout ID. Both bouts are present.
Overall, 23 bouts have no round statistics. Treat these as missing data.

There are 8,698 decisive bouts in PostgreSQL and 8,705 in the training export.
When building database snapshots, account for opponents whose histories include
the seven omitted bouts. The integration tests use counts for this source snapshot.
Review the expected totals when updating the exports.

To inspect the latest run in TablePlus, use the following query.

```sql
SELECT source_file, source_row, error_message, raw_data
FROM import_errors
WHERE import_run_id = (SELECT max(id) FROM import_runs)
ORDER BY source_file, source_row;
```

## PostgreSQL feature snapshots

After the original manual import, run the following command for the v1
serving catalog. For expanded features, also run the Phase 6.3.8 backfill
below. The weekly updater refreshes both versions inside one transaction.

```bash
.venv/bin/python -m snapshots.run
```

The command reads PostgreSQL profiles and appearances once each. It uses
database fighter IDs to distinguish namesakes. Both snapshot sets use the
same daily history and statistics calculations as the JSON catalog. The
command runs independently of CSV files, the saved model and FastAPI.

- Historical rows cover each fighter on each date they fought. A fighter
  who competed twice on one day gets one row that excludes both outcomes.
- Latest rows cover fighters with at least one recorded appearance. The
  cutoff is the day after the most recent recorded bout. Ineligible fighters
  have a snapshot but need a decisive result before prediction.
- `data_through` is the last included calendar day. `last_fight_date` is
  the fighter's previous appearance, including draws and no-contests.
- One transaction writes both sets. Repeating the command updates changed
  rows and retains earlier cutoffs and other feature versions. A previous
  latest cutoff may have rows for fighters who did not fight on that date.
  Join against event appearances when selecting fight-day training rows.

The original import produces 17,617 fighter-date rows and 2,743 latest rows
as of August 30, 2026. The seven excluded bouts affect seven latest records
and three subsequent fight-day records compared with the CSV history.
These differences also affect the API. Restart FastAPI after regenerating snapshots.

To view the latest snapshots in TablePlus, run this query.

```sql
WITH current_version AS (
    SELECT * FROM feature_snapshots
    WHERE feature_version = 'phase1-six-differences-v1'
)
SELECT f.name, s.*
FROM current_version s
JOIN fighters f ON f.id = s.fighter_id
WHERE s.as_of_date = (SELECT max(as_of_date) FROM current_version)
ORDER BY f.name, f.id;
```

## Saturday GitHub updates

Run the initial historical import and snapshot generation once before enabling
updates. The scheduled job reads the public Greco1899 repository. It checks
the current GitHub commit, then downloads all four CSVs from that exact
revision only when the commit changes. The temporary downloads are removed
after the run. Files in `data/`, the original offline JSON, and the saved model
stay unchanged. PostgreSQL holds the live history and API snapshots.

### macOS setup and operation

Run these commands from the checkout with Docker Desktop running. Install the
per-user LaunchAgent once. Keep the checkout and its virtual environment in
place. The job runs on Saturdays at 11:55 p.m. in the Mac's local time zone.

```bash
.venv/bin/python -m ingestion.schedule
launchctl print "gui/$(id -u)/local.ufcprediction.weekly"
tail -n 30 ~/Library/Logs/local.ufcprediction.weekly.log
```

The job starts the Compose database and waits for its health check. The Mac
must be logged in with Docker Desktop available and have internet access.
If asleep at the scheduled time, launchd can run the job on wake. An upstream
update published after the check waits until the following Saturday. To run a
check immediately, use `.venv/bin/python -m ingestion.weekly`. With PostgreSQL
already running, use `.venv/bin/python -m ingestion.update --force` to retry the
same revision after a correction. No automatic model training occurs.

To disable the job, run
`launchctl bootout "gui/$(id -u)/local.ufcprediction.weekly"` and move
`~/Library/LaunchAgents/local.ufcprediction.weekly.plist` out of LaunchAgents
before logging in again.

### Validation and recovery

The importer checks headers, row widths, IDs, previously imported keys and
round coverage. Known missing profiles and historical stat gaps are logged.
Anthony Romero is listed in `unresolved_names` because the export has two
profiles and no verified fighter ID in the fight results. Remove that entry
when the correct identity is established and add a profile mapping before
reprocessing. Future unknown duplicate identities stop the update for review.

History, v1 and v2 snapshots and the completed revision are committed together.
The update checks that both versions report the same historical count, latest
count and cutoff. The report separates `snapshots` (v1) and `expanded_snapshots`
(v2). Unchanged GitHub revisions still skip the entire refresh.
A failed update leaves the last successful revision active. Check the job log
for network or Docker errors and inspect `import_errors` for row details. A
failed revision remains eligible for retry. No changes produce no new run row.

```sql
SELECT id, status, finished_at, source_hashes ->> 'github_commit' AS github_commit,
       rows_inserted, rows_updated, rows_rejected
FROM import_runs
ORDER BY id DESC
LIMIT 10;
```

The first scheduled-job test used commit `32a944381ee622963a979cc40fa6a9c12d401f4e`.
It loaded 9,032 bouts through December 12, 2026. Of 142 rejected source rows,
18 were bouts without a confirmed profile for both fighters, 78 were their
stats, 42 were empty placeholders and four were ambiguous historical stats.
These totals include the original exclusions. The latest December 13 batch
had 2,776 fighters. Earlier latest batches remain available as dated snapshots.

## Phase 6.1 and 6.2 training and validation

With PostgreSQL running and historical snapshots populated, run these from
the project root. Neither command modifies the database or the serving model.

```bash
.venv/bin/python train_model.py
.venv/bin/python -m training.walk_forward
```

The first command fits a logistic regression baseline. Its pipeline and
metadata go in `artifacts/phase6-postgres-baseline/`. The second command
writes `walk_forward.json` there, with per-year and pooled scores, annual
means and standard deviations, and calibration by probability band. Each
command records a hash of the ordered development rows. Compare the hashes
before comparing runs if ingestion has updated historical records.

### Training data

`training/data.py` selects one row per decisive bout and joins both fighters
to the required snapshot version on their exact event date. Missing snapshots
stop training. Missing measurements remain null until the training-fold
imputer is fitted. Debuts are retained. Results define the target only.
The query excludes all bouts from January 1, 2026 onward.

On the original import, all 8,345 pre-2026 rows matched the legacy CSV and
the refitted model reproduced the serving model's probabilities within
1e-12. The updated database adds eight UFC 1 bouts dated November 12, 1993.
They change 29 later rows. All 8,353 database rows were cross-checked
against a separate chronological calculation from raw appearances.

The fixed April 22, 2023 split uses 6,967 fights for training and 1,386
for development validation through 2025. Its accuracy was 58.95%, log loss
0.66335 and Brier score 0.23549. The legacy report used a different evaluation
period that extended into 2026. Some 2026 outcomes have therefore already
contributed to previous project metrics. Use a prospective period for a
strictly unseen final assessment.

### Walk-forward comparison

Each year from 2019 through 2025 gets its own fresh model trained only on
earlier years. The rolling alternatives restrict training examples to the
previous 1, 5 or 10 full years. Fighter statistics always use the full
available history strictly before the bout, including earlier events in the
validation year. Each fold fits preprocessing on its own training data.
Mirroring happens after splitting. Both orientations of a bout remain together.

Pooled results cover 3,485 distinct validation fights and 6,970 orientations
per window. Annual standard deviations measure year-to-year variation in
percentage points. They are not confidence intervals.

| Training history | Pooled accuracy | Annual accuracy SD | Log loss | Brier | ROC-AUC |
| --- | ---: | ---: | ---: | ---: | ---: |
| Expanding | 58.85% | 1.64 | 0.66934 | 0.23836 | 0.62410 |
| Previous year | 59.97% | 2.23 | 0.66827 | 0.23782 | 0.62747 |
| Previous 5 years | 58.77% | 1.70 | 0.66767 | 0.23758 | 0.62788 |
| Previous 10 years | 58.71% | 1.86 | 0.66909 | 0.23825 | 0.62466 |

Window comparisons are for model selection only. No window is promoted
automatically. The weekly updater continues to refresh data without training.

## Expanded snapshot design

See the [Phase 6.3.2 schema and feature definitions](docs/feature-snapshots-v2.md)
for the 40 candidate features, supporting totals, exposure rules and migration
notes. The model and serving catalog use v1. The scheduled writer refreshes both versions.

## Phase 6.3.3 fighter-bout aggregation

With PostgreSQL running, build an in-memory DataFrame from the imported history.

```python
from database.connection import get_engine
from training.aggregation import build_fighter_bout_stats

with get_engine().connect() as connection:
    fighter_bout_stats = build_fighter_bout_stats(connection)
```

Each row represents one fighter in one bout. The unique key is
`(bout_id, fighter_id)`. The `fight_id` field contains the UFCStats identifier.
Draws, no-contests and appearances with no measurements remain in the frame.
Opponent totals include significant strikes faced and absorbed, knockdowns
suffered, takedowns faced and conceded, and opponent control time.

- `fight_seconds` includes every completed round and the elapsed final round.
- `stats_seconds` includes rounds with complete non-control counts for both
  fighters. Missing or one-sided rounds contribute no measurements for either side.
- `control_measured_seconds` covers the subset with both control clocks present.
- `measured_rounds` and `control_measured_rounds` count those two sets of rounds.
  Totals without observations stay null. Measured zeros stay zero.

These are post-fight observations. Only use rows from strictly earlier dates
when generating pre-fight features. The aggregation reads the original
`round_stats` table and creates no permanent table or v2 snapshots.

## Phase 6.3.4 pre-fight striking and grappling

```python
import pandas as pd
from database.connection import get_engine
from training.aggregation import build_fighter_bout_stats
from training.performance import build_performance_history, performance_rates

with get_engine().connect() as connection:
    bouts = build_fighter_bout_stats(connection)

cutoff = bouts["event_date"].max() + pd.Timedelta(days=1)
history = build_performance_history(bouts, as_of=cutoff)
rates = performance_rates(history)
```

Omit `as_of` for fight dates only. With a cutoff, the function excludes bouts
on and after that date and adds a cutoff row for each fighter seen before it.
Both frames use `fighter_id` and `as_of_date` as their keys. A fighter with
multiple bouts on a date has one pre-day record. Every appearance, including
draws and no-contests, contributes its observed performance to later dates.

The history frame supplies the 20 counts and durations for later snapshot
assembly. The rates frame previews the 17 unsmoothed PostgreSQL outputs.
A zero denominator produces a missing rate. A round without control clocks
can still contribute strikes and takedowns. Neither function writes to the
database. Keep generated rates out of snapshot inserts.

## Phase 6.3.5–6.3.7 form, Elo and smoothing

Use the fighter-bout DataFrame above to preview the expanded features in memory.
The history builders share the same fighter and date keys. Validate those keys
before combining the results.

```python
from training.elo import build_elo_history
from training.form import build_form_history
from training.performance import KEYS
from training.smoothing import RateSmoother

combined = history.copy()
for build in (build_form_history, build_elo_history):
    other = build(bouts, as_of=cutoff)
    pd.testing.assert_frame_equal(combined[KEYS], other[KEYS], check_dtype=False)
    combined = combined.merge(other, on=KEYS, validate="one_to_one")

train = combined.loc[combined["as_of_date"] < "2025-01-01"]
validation = combined.loc[combined["as_of_date"].between("2025-01-01", "2025-12-31")]
smoother = RateSmoother().fit(train, cutoff="2025-01-01")
preview = smoother.transform(validation)
```

See [feature definitions and assumptions](docs/feature-snapshots-v2.md) and
the [division-change study](docs/weight-class-analysis.md). These previews
leave PostgreSQL and the six-feature serving pipeline unchanged.

## Phase 6.3.8 expanded PostgreSQL snapshots

With migrations applied and fight history loaded, populate v2 from PostgreSQL
without downloading data or retraining the model.

```bash
.venv/bin/python -m database.expanded_snapshots
```

The command checks out the same transaction lock as ingestion, rebuilds
fight-day and latest rows and writes changes only for `phase6-expanded-v2`.
Repeating it with unchanged input should report zero inserts and updates.
The Saturday updater performs this work automatically on new revisions.
Run the command once for an existing database even if GitHub has no new data.

To inspect the latest batch in TablePlus, use the following query.

```sql
WITH expanded AS (
    SELECT * FROM feature_snapshots
    WHERE feature_version = 'phase6-expanded-v2'
)
SELECT f.name, s.as_of_date, s.prior_fights, s.elo_rating, s.avg_opponent_elo,
       s.last_5_win_rate, s.finish_rate, s.sig_strike_accuracy, s.takedown_defense
FROM expanded s
JOIN fighters f ON f.id = s.fighter_id
WHERE s.as_of_date = (SELECT max(as_of_date) FROM expanded)
ORDER BY s.elo_rating DESC, f.id;
```

The legacy CLI uses six inputs. For expanded training, join on the fighter,
event date and explicit version. Earlier latest batches are retained, so all
rows in a version do not necessarily correspond to historical bouts. Fit
smoothing on training folds only. Training and evaluation exclude the Phase 7.8 serving adjustment.

## Phase 6.3.9–6.3.10 walk-forward experiments and selection

Run `.venv/bin/python -m training.experiments` after populating both snapshot
versions. The command uses a read-only transaction. It checks the six original
inputs and every annual baseline score against the Phase 6.2 reference before
running comparisons. A changed development dataset requires reviewing that
reference. It writes local results only. The Google Sheets tracker is a copy
of the run, with no automatic synchronization.

The 68 logistic regression configurations use the same 3,485 validation
bouts in seven expanding folds from 2019 to 2025. Each training fold ends
before January 1 of the validation year. A fighter's pre-bout statistics can
include completed fights earlier in the validation year. Smoothing priors,
imputation, scaling, PCA and regression are fitted only on training data.
Each fight is scored in both orientations after splitting. Pooled metrics
weight bouts equally. The 2026 holdout is excluded.

See [the experiment leaderboard](artifacts/phase6-experiments/experiments.csv),
[annual scores](artifacts/phase6-experiments/yearly_metrics.csv),
[feature decisions](artifacts/phase6-experiments/feature_selection.csv),
[correlations](artifacts/phase6-experiments/correlations.csv) and
[the full configurations](artifacts/phase6-experiments/results.json).

| ID | Configuration | Accuracy | Log loss | Brier | ROC AUC |
|---|---|---:|---:|---:|---:|
| E001 | Original six | 58.85% | 0.66934 | 0.23836 | 0.62410 |
| E002 | All 40 | 62.09% | 0.65455 | 0.23080 | 0.66041 |
| E046 | Remove recent takedown defense | 62.55% | 0.65413 | 0.23061 | 0.66113 |
| E056 | Rolling selection | 61.49% | 0.65654 | 0.23178 | 0.65589 |
| E067 | Default smoothing and 95% PCA | 62.15% | 0.64905 | 0.22877 | 0.66723 |
| E068 | Double smoothing | 62.41% | 0.64937 | 0.22885 | 0.66745 |

For individual ablations, a positive loss change means removing that input
worsened pooled log loss relative to E002. The 23 positive inputs form an
exploratory shortlist. E056 starts with all 40 in 2019 and reselects using
only completed validation years. Its score does not evaluate the final fixed
shortlist. Correlations are descriptive pairwise Pearson values with absolute
magnitude at least 0.7. They do not determine selection.

Carry E067 and E068 into model comparison. The small loss gap is exploratory
after comparing many variants. No model was promoted and no stored feature
was dropped. The API used six inputs until the Phase 7 release.

## Phase 6.3.11 generalization and paired comparisons

Run the following from the repository root. The middle command reads only
the saved results. The first and last use read-only PostgreSQL transactions.

```bash
.venv/bin/python -m training.experiments
.venv/bin/python -m training.diagnostics
.venv/bin/python -m training.learning_curves
```

Files are under `artifacts/phase6-experiments/`. Re-run all three after
changing the experiments. The Google Sheets tracker is a point-in-time copy.

- `yearly_metrics.csv` includes in-sample and validation accuracy, log loss,
  Brier score and ROC AUC. Gaps are training minus validation. A positive
  accuracy or AUC gap and a negative loss or Brier gap favor training.
  `generalization.csv` averages annual scores equally. The leaderboard pools
  validation predictions instead. Training cohorts overlap across years.
- `predictions.csv` has one row per unique validation fight. Each experiment
  column contains the probability that side A wins. Its `_reverse` column
  records the probability that side B wins after swapping. Saving both
  preserves exact threshold behavior near 50%. The diagnostic replay checks
  all annual scores and complementary probabilities before comparing models.
- `comparisons.csv` contains 67 comparisons against E001, 66 against E002
  and three among E066–E068. All changes are candidate minus reference.
  Each bout contributes the mean of its two orientations. A changed winner
  on swap earns half credit. Only the two-sided exact McNemar test excludes
  such bouts for either model, recorded in `excluded`. Wins and losses count
  discordant pairs. Holm correction covers all 136 accuracy p-values.
- The 95% percentile intervals use 10,000 paired resamples of whole event
  dates within each year (seed 6311), holding fitted models fixed. Intervals
  for accuracy, log loss and Brier are pointwise. They do not correct for
  multiple comparisons. McNemar assumes independent fights. Repeated fighters
  and overlapping training histories may create dependence across dates.
- `learning_curves.csv` compares 1, 2, 5 and 10 recent training years and
  all prior history on the same 515 bouts from 2025. Each window refits
  preprocessing, smoothing where applicable and the classifier. Career
  histories still use earlier bouts. E056 holds the 2025 feature list
  fixed. Expanding the window changes both sample size and fight era.

E002 gained 3.24 percentage points over E001 (95% interval +1.56 to
+4.94, Holm p = 0.02805). None of the tested alternatives improved accuracy
over E002 at the corrected 5% threshold. E068 improved log loss over E002
by 0.00518, while E067's 0.00032 advantage over E068 had an interval
spanning zero. These comparisons inform model selection on development data.
No 2026 outcomes enter these diagnostics.

## Phase 6.3.12 matchup representations

Run `.venv/bin/python -m training.representations` after Phase 6.3.11.
The runner checks both orientations against the saved E068 predictions and
writes [results](artifacts/phase6-experiments/representations/summary.csv),
[paired comparisons](artifacts/phase6-experiments/representations/comparisons.csv),
per-fight predictions and yearly JSON in the same subdirectory.

Four layouts use double smoothing, logistic regression with C = 1 and
no PCA on the same 2019–2025 expanding folds. Missing values are imputed
after constructing each layout. Individual columns swap sides when mirrored.
For the 80- and 120-column layouts, average the forward probability and
one minus the reverse probability to remove small solver-dependent order
effects. Signed differences and interactions negate on swap.

| ID | Inputs | Accuracy | Log loss |
|---|---|---:|---:|
| R00 | 40 differences | 62.41% | 0.64937 |
| R01 | 80 individual stats | 62.35% | 0.64877 |
| R02 | 120 individual stats and differences | 62.21% | 0.64900 |
| R03 | 40 differences and six interactions | 62.50% | 0.65003 |

R03 subtracts B's product from A's for each of the following terms.

- Takedowns per 15 minutes × opponent takedown vulnerability
- Significant strike accuracy × opponent striking vulnerability
- Knockdowns per 15 minutes × opponent knockdowns suffered per 15 minutes
- Submission attempts per 15 minutes × opponent submission loss rate
- Positive reach advantage in inches × significant strike attempts per minute
- Age relative to 30 × years since last appearance

Vulnerability is one minus the corresponding defense rate. The three
accuracy comparisons against R00 form a separate Holm family. All paired
95% intervals for accuracy and log loss include zero. Keep R00 as the
linear reference. Test individual stats again with nonlinear models.

## Phase 6.4 model comparison

With the development snapshots and E068 predictions in place, run

```bash
.venv/bin/python -m pip install -r requirements-training.txt
scripts/python-training -m training.model_comparison
scripts/python-training -m unittest tests.test_comparison_models tests.test_model_comparison_parity
```

The launcher uses the project virtual environment. On macOS it can use
scikit-learn's bundled OpenMP library when Homebrew's libomp is absent.
XGBoost is only required for training comparisons.

Each model uses the same 3,485 validation bouts across seven expanding
2019–2025 folds, double smoothing and no PCA. Each fold fits its own
imputer on earlier fights. The runner verifies both logistic probabilities
against E068. For trees it averages the forward estimate with one minus
the reversed estimate to make predictions consistent when fighters swap.
Scores average both orders, so an exact 50% tie receives half credit.

| ID | Model | Inputs | Accuracy | Log loss | Mean train − validation accuracy |
|---|---|---|---:|---:|---:|
| M01 | Logistic regression | 40 differences | 62.41% | 0.64937 | 0.52 pp |
| M02 | Random forest | 40 differences | 60.75% | 0.65703 | 11.10 pp |
| M03 | Random forest | 80 individual | 61.55% | 0.66155 | 15.35 pp |
| M04 | Random forest | 120 combined | 60.89% | 0.65820 | 14.48 pp |
| M05 | XGBoost | 40 differences | 61.33% | 0.65348 | 4.14 pp |
| M06 | XGBoost | 80 individual | 61.87% | 0.65631 | 6.88 pp |
| M07 | XGBoost | 120 combined | 61.26% | 0.65320 | 6.85 pp |

Accuracy and log loss pool all bouts. Gaps weight years equally.
M01 led on both metrics with these fixed settings. No accuracy difference
from M01 passed the 5% threshold after Holm correction across six tests.
The paired 95% intervals resample event dates within years and apply
to each comparison individually. Keep M01 as the reference for tuning.

See the [summary](artifacts/phase6-comparison/summary.csv),
[annual metrics](artifacts/phase6-comparison/yearly_metrics.csv),
[paired comparisons](artifacts/phase6-comparison/comparisons.csv),
[per-bout probabilities](artifacts/phase6-comparison/predictions.csv)
and [settings and feature order](artifacts/phase6-comparison/results.json).
The runner excludes 2026 and leaves the served pipeline unchanged.

## Phase 6.5 hyperparameter tuning

Use the Phase 6.4 environment, saved comparison and matching development
database. Run the search and its tests with

```bash
scripts/python-training -m training.tuning
scripts/python-training -m unittest tests.test_tuning
```

For each of the seven model and input combinations, option 0 repeats
Phase 6.4. The runner checks both fighter orders against the saved
probabilities. It compares six logistic regularization strengths, four
forest settings per layout and five XGBoost settings per layout. The
[grid](training/tuning.py) focuses on simpler trees and stronger
regularization. All 33 candidates use the same double smoothing and
expanding windows as Phase 6.4.

The runner fits each candidate for ten annual folds, 2016–2025. Each
fit uses earlier bouts only. To choose a setting for 2019 it pools losses
from 2016–2018, weighting each bout equally. For 2020 it adds the 2019
results, and so on. Exact ties favor the earlier grid entry. The reported
2019–2025 scores measure this annual selection procedure. The proposed
settings for a future fit use results through 2025 and have no holdout
score. These are development estimates because earlier experiments
informed the feature sets and search ranges.

- [Search scores](artifacts/phase6-tuning/search.csv) and [annual choices](artifacts/phase6-tuning/choices.csv)
- [Settings and proposed parameters](artifacts/phase6-tuning/results.json)
- [Summary](artifacts/phase6-tuning/summary.csv) and [annual metrics](artifacts/phase6-tuning/yearly_metrics.csv)
- [Per-bout probabilities](artifacts/phase6-tuning/predictions.csv) and [paired comparisons against M01](artifacts/phase6-tuning/comparisons.csv)

| ID | Model | Inputs | Accuracy | Log loss | Mean train − validation accuracy |
|---|---|---|---:|---:|---:|
| M01 | Fixed logistic regression | 40 differences | 62.41% | 0.64937 | 0.52 pp |
| T01 | Logistic regression | 40 differences | 62.73% | 0.64836 | 0.11 pp |
| T02 | Random forest | 40 differences | 60.83% | 0.65599 | 6.06 pp |
| T03 | Random forest | 80 individual | 61.28% | 0.66002 | 10.35 pp |
| T04 | Random forest | 120 combined | 60.89% | 0.65625 | 9.08 pp |
| T05 | XGBoost | 40 differences | 61.10% | 0.65386 | 4.01 pp |
| T06 | XGBoost | 80 individual | 61.87% | 0.65631 | 6.88 pp |
| T07 | XGBoost | 120 combined | 61.26% | 0.65320 | 6.85 pp |

T01 gained 11 correct picks over M01. The paired 95% accuracy interval
spans −0.37 to +1.00 percentage points. The log loss interval also
includes zero. None of the seven paired accuracy tests passed Holm
correction at 5%. The leading candidate for a future fit uses logistic
regression with C = 0.003, selected using all development years. T01
used C = 0.03 in 2019, 0.01 in 2020–2021 and 0.003 in 2022–2025.

## Phase 6.6 CatBoost, generalized additive models and ensembles

Use the Phase 6.5 development database and saved T01 predictions.

```bash
.venv/bin/python -m pip install -r requirements-training.txt
scripts/python-training -m training.alternatives
scripts/python-training -m training.ensembles
scripts/python-training -m unittest tests.test_alternatives
```

The first runner fits 21 candidates on ten expanding annual folds
(2016–2025). It uses the same 40 differences, 80 individual statistics
and 120 combined inputs as Phase 6.4. Each layout has three CatBoost
settings and four logistic GAM settings. The GAM adds regularized cubic
spline terms for each input, with three or five uniform knots and
C of 0.001 or 0.01. Imputation, knots and scaling use each training
fold only. Both models average predictions across fighter orders.

The second runner replays the saved predictions without fitting the base
models again. For each year from 2019, it picks the layout and setting
with the lowest pooled log loss in earlier years within each family.
C120_2 won each CatBoost selection. The GAM used G120_0 through 2020
and G80_0 thereafter. The codes identify the family, input count and
zero-based setting in [settings.json](artifacts/phase6-alternatives/settings.json).

All blends combine T01 and the two annual selections. They start with
equal probability weights in 2019. For each subsequent year, the weighted
blend minimizes log loss subject to nonnegative weights summing to one.
Stacking fits logistic regression on the three log odds without an
intercept. Both use earlier out-of-fold predictions only. Stacking
coefficients need not sum to one. In-sample metrics apply to base models
only. The 2026 holdout and production pipeline remain unchanged.

| Method | Accuracy | Log loss | ROC AUC |
|---|---:|---:|---:|
| T01 tuned logistic | 62.73% | 0.64836 | 0.66899 |
| CatBoost | 61.64% | 0.65199 | 0.66491 |
| Logistic GAM | 61.69% | 0.64826 | 0.66750 |
| Equal average | 62.53% | 0.64586 | 0.67402 |
| Learned weights | 62.67% | 0.64610 | 0.67380 |
| Stacking | 62.64% | 0.64574 | 0.67318 |

T01 remains the accuracy benchmark on 3,485 development bouts. Stacking
reduced log loss by 0.00262, with a paired 95% interval for the change
of −0.00551 to +0.00027. No accuracy difference passed Holm correction
across five tests. See [annual results](artifacts/phase6-alternatives/yearly_metrics.csv),
[ensemble parameters](artifacts/phase6-alternatives/weights.csv),
[error correlations](artifacts/phase6-alternatives/diversity.csv) and
[paired comparisons](artifacts/phase6-alternatives/comparisons.csv).

## Phase 6.7 opponent-adjusted performance

Use the Phase 6.5 T01 predictions and matching PostgreSQL development data.

```bash
scripts/python-training -m training.adjusted_experiments
scripts/python-training -m unittest discover -s tests -p 'test_adjusted*.py'
```

The runner excludes 2026 in SQL and checks the cumulative totals of all
16,913 fighter-day snapshots against 8,504 earlier bouts. Of these bouts,
23 lacked measured statistics and 210 lacked measured control time. Only
measured rounds contribute to the relevant exposure. The eight extra
features exist in memory for training. No schema migration is required.

For each historical bout, estimate the opponent's usual rate from their
snapshot before that day. Shrink the rate toward the pooled rate across
earlier fight days, then multiply by the bout's measured exposure to
estimate an expected count. Offense uses actual minus expected. Defense
uses expected minus actual so higher values always favor the fighter.

| Adjusted metric | Opponent reference | Exposure |
|---|---|---|
| Significant strikes landed per minute | Absorbed | Measured seconds |
| Significant strikes absorbed per minute | Landed | Measured seconds |
| Significant strike accuracy | Fraction of strikes faced that landed | Attempts |
| Significant strike defense | Accuracy | Strikes faced |
| Knockdowns per 15 minutes | Knockdowns suffered | Measured seconds |
| Takedown accuracy | Fraction of takedowns faced that succeeded | Attempts |
| Takedown defense | Takedown accuracy | Takedowns faced |
| Control fraction | Control conceded | Seconds with control data |

Sum each fighter's signed count differences strictly before the prediction
day. Divide by cumulative eligible exposure plus the smoothing strength,
then convert to the stated units. Both smoothing steps use 1,200 seconds,
100 strike attempts or 10 takedown attempts. With no population history,
use an observed opponent rate if available. Skip the contribution when
neither rate exists. Fighters with no eligible exposure start at zero.
Same-day appearances cannot inform one another.

Each experiment reuses T01's annual regularization choices. The runner
checks both orders of all 3,485 validation fights against T01 before
testing changes. A04 replaces only the eight corresponding rates and
retains the other 32 features, including related differentials.

| ID | Experiment | Inputs | Accuracy | Log loss | Brier |
|---|---|---:|---:|---:|---:|
| T01 | Tuned logistic | 40 | 62.73% | 0.64836 | 0.22841 |
| A01 | Add striking | 45 | 62.53% | 0.64621 | 0.22736 |
| A02 | Add grappling | 43 | 62.24% | 0.64800 | 0.22825 |
| A03 | Add all eight | 48 | 62.90% | 0.64630 | 0.22741 |
| A04 | Replace eight rates | 40 | 62.55% | 0.64609 | 0.22734 |

A03 gained six correct picks. Its paired 95% accuracy interval spans
−0.52 to +0.86 percentage points. No accuracy comparison passed Holm
correction. A01, A03 and A04 lowered log loss with individual 95%
intervals below zero. These intervals resample event dates within each
year and do not correct for multiple experiments. Keep T01 as the
development benchmark and A03 as a candidate for further testing.

See [summary](artifacts/phase6-adjusted/summary.csv),
[annual metrics](artifacts/phase6-adjusted/yearly_metrics.csv),
[paired differences](artifacts/phase6-adjusted/comparisons.csv),
[predictions](artifacts/phase6-adjusted/predictions.csv) and
[feature definitions and settings](artifacts/phase6-adjusted/results.json).

## Phase 6.8 recency and performance trends

Use the matching Phase 6.7 development database and saved predictions.

```bash
scripts/python-training -m training.recency_experiments
scripts/python-training -m unittest tests.test_recency
```

The runner reproduces both fighter orders for T01 (40 inputs) and A03
(48 inputs) and reuses their annual logistic regularization. Each reference
has five variants on the same 3,485 validation bouts from 2019–2025.
The SQL cutoff excludes 2026. All new features are training-only.

The nine measures are decisive win rate, significant strike differential
per minute, significant strike accuracy and defense, knockdowns per 15
minutes, takedown accuracy and defense, control differential and submission
attempts per 15 minutes. Existing short-window and opponent-adjusted
features stay fixed. Thus the reference models already capture some form.

- **Decay** replaces those nine rates with weighted estimates. Each prior
  count and exposure receives weight 2 raised to the power of negative
  elapsed years divided by the half-life. A year is 365.25 days. The
  estimates shrink toward each fighter's fold-specific smoothed career
  rate using four decisive fights, 1,200 seconds, 100 strike attempts or
  ten takedown attempts. A long layoff pulls the estimate toward career form.
- **Trends** adds nine annual slopes. Each slope uses exposure-weighted
  linear regression with a three-year half-life. The denominator adds
  the same smoothing exposure times one year squared to shrink noisy
  slopes toward zero. Fewer than two measured fight dates give zero.
- **Timing** groups all same-day appearances before shifting cumulative
  sums. Missing measurements contribute no exposure. Draws and no contests
  contribute measured performance but no decisive win-rate observation.

| Variant | T01 accuracy | T01 log loss | A03 accuracy | A03 log loss |
|---|---:|---:|---:|---:|
| Reference | 62.73% | 0.64836 | 62.90% | 0.64630 |
| Trends | 62.35% | 0.64917 | 62.81% | 0.64711 |
| One-year decay | 62.04% | 0.64815 | 62.44% | 0.64624 |
| One-year decay and trends | 62.27% | 0.64904 | 62.35% | 0.64707 |
| Three-year decay | 62.32% | 0.64824 | 62.64% | 0.64651 |
| Three-year decay and trends | 62.21% | 0.64911 | 62.44% | 0.64733 |

Every variant picked fewer winners than its matching reference. No
accuracy change passed Holm correction across the ten paired tests.
Both one-year log loss improvements had individual 95% intervals
spanning zero. Keep the earlier features for subsequent experiments.

See [scores](artifacts/phase6-recency/summary.csv),
[annual results](artifacts/phase6-recency/yearly_metrics.csv),
[paired tests](artifacts/phase6-recency/comparisons.csv),
[predictions](artifacts/phase6-recency/predictions.csv) and
[settings](artifacts/phase6-recency/results.json).
