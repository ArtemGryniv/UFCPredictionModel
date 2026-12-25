# Octagon Analytics

[Live application](https://octagonanalytics.denmarkeast.cloudapp.azure.com/) · [API health](https://octagonanalytics.denmarkeast.cloudapp.azure.com/api/v1/health)

Octagon Analytics estimates each fighter’s chance of winning a UFC matchup using information available before the fight. Users can search for fighters, compare their histories and statistics, and see which differences contribute most to a prediction.

## Architecture

```mermaid
flowchart LR
    Data[UFCStats CSV files] --> Import[Python ingestion and validation]
    Import --> DB[(Azure Database for PostgreSQL)]
    DB -->|Historical snapshots| Train[Training and calibration]
    Train -->|Versioned model| API[FastAPI and Uvicorn]
    DB -->|Published fighter snapshots| API
    Browser[Browser] <-->|HTTPS| Caddy[Caddy]
    Caddy -->|Static files| UI[React and TypeScript]
    Caddy <-->|API requests| API
```

- **Data pipeline.** The [ingestion code](ingestion/) validates [UFCStats exports](https://github.com/Greco1899/scrape_ufc_stats) and loads events, fighters, bouts and round statistics into PostgreSQL. Dated snapshots let training reconstruct what was known before each bout.
- **Model.** The [training pipeline](training/) compares fighters across 48 features, including recent form, striking, grappling and opponent-adjusted performance. Walk-forward validation used earlier fights to select and calibrate a logistic regression model for later events.
- **Inference.** [FastAPI](api.py) loads the model and [fighter catalog](database/serving_snapshots.py) into memory at startup. Prediction requests use precomputed statistics without a database round trip. The API checks for new snapshots every minute and keeps the previous catalog if a refresh fails.
- **Web application.** The [React and TypeScript frontend](frontend/src/) displays win probabilities, fighter comparisons, prediction explanations and model calibration. Caddy serves the frontend and proxies API requests to Uvicorn on the same Azure VM.

## Model results

The [released model](artifacts/phase7-v1/metadata.json) trained on **8,353 decisive fights** through December 2025. We froze the model weights and evaluated **521 fights** from January 24 through December 12, 2026. Each of the two 50/50 predictions earned half credit.

| Evaluation | Fights | Accuracy | Log loss | ROC AUC |
|---|---:|---:|---:|---:|
| Walk-forward validation, 2019–2025 | 3,485 | 62.84% | 0.6466 | 0.6720 |
| Chronological holdout, 2026 | 521 | 63.92% | 0.6390 | 0.6923 |

The model beat a fighter win-rate baseline of 59.98% by **3.94 percentage points** on the same holdout. This was a historical evaluation. Earlier experiments had already examined some 2026 results. [View individual predictions](artifacts/phase7-v1/predictions.csv).

## Production

The application runs on an Ubuntu VM in Azure Denmark East. Caddy terminates HTTPS, systemd manages the API process, and a read-only database role provides access to published data. The health endpoint reports readiness, model version and data freshness. Production ingestion is still manual.

### Prediction API performance

A separate Azure VM in the same region ran [k6 tests](performance/CAPACITY.md) against the public HTTPS endpoint `POST /api/v1/predictions`. The table shows two completed runs. Latency includes the time measured by the client for each prediction request.

| Workload | Duration | Valid predictions | Average | p95 | p99 | Errors | Dropped iterations |
|---|---:|---:|---:|---:|---:|---:|---:|
| 100 requests/sec | 15 min | 90,000 | 5.47 ms | 6 ms | 7 ms | 0 | 0 |
| 225 requests/sec | 30 sec | 6,751 | 4.85 ms | 6 ms | 12 ms | 0 | 0 |

**225 requests/sec was the highest completed 30-second stage.** Other runs stopped early, including a 200 requests/sec retry with 28 timeouts. Production monitoring showed bursts of swap reads and disk wait during stalls. The cause and maximum sustainable throughput remain open questions.
