# Production readiness review · December 22, 2026

**Proceed to staging. Hold public launch until the hosting checks below pass.**
This review covers the Phase 7 model and local application. No deployment or
AWS measurements were made.

## Local evidence

- Python 3.12 passed 194 tests including disposable PostgreSQL 17 databases,
  Alembic round trips, constraints, snapshot leakage checks, transactional
  rollback, API input errors, refresh, CORS and model parity. The existing
  application database was used for reads only.
- A clean checkout with the original four untracked CSVs required two additional
  fixture generation steps now documented in the README. With dev dependencies
  it passed 160 tests and skipped 32 database and two optional training tests.
  All five production API routes also worked from this fresh environment.
- The live export at Greco1899 revision
  `32a944381ee622963a979cc40fa6a9c12d401f4e` updated a disposable database
  after a simulated timeout. Repeating the revision skipped the import.
  Each snapshot version contained 17,969 historical and 2,776 latest records.
  The 142 excluded source records included 18 bouts missing profiles, 78
  related round rows, 42 invalid round numbers and four ambiguous round rows.
  The model file stayed unchanged.
- The production frontend built successfully. All 20 Vitest checks and 48
  Playwright cases passed across Chrome, Firefox and WebKit. Ten emulated
  viewports ranged from 320×568 to 2560×1440. Keyboard navigation, failure
  recovery, filtering, weight warnings and screenshots were checked. This is
  not a full accessibility audit or physical-device test.
- The class and UFC data links responded successfully. The project's GitHub
  URL matches the configured remote but returned 404 anonymously. Confirm
  repo visibility before sharing with recruiters. LinkedIn rejected automated
  requests. The email link was verified without sending a message.

## Model and data limitations

The saved report reproduced exactly. Chronological refitting reproduced
63.92% accuracy, 0.63904 log loss, 0.22324 Brier score and 0.69228 ROC AUC
on 521 fights. The 8,874 × 48 feature matrix agreed within 1e-10. Checks
covered 100 eligible live pairs in both orders and 1,176 synthetic weight cases.

The website requires prior decisive UFC experience. Only 416 test fights
met that rule, with 263 correct (63.22%) before the manual weight rule.
Keep the all-fight score separate from a prospective evaluation of user
matchups. Earlier project experiments saw some 2026 outcomes. The ordering of
some historical same-day bouts relies on source IDs for subsequent form.
Same-day results are excluded from that day's inputs.

## Local performance

One Uvicorn worker on the development Mac, loopback HTTP, warm connections,
preloaded catalog, no access logging. Each request rotated through eligible
fighters. Times are client-side milliseconds. Percentiles use nearest ranks.

| Workload | Requests | Requests/s | p50 | p95 | p99 | Errors |
|---|---:|---:|---:|---:|---:|---:|
| Predictions paced over 30 s | 3,000 | 100 | 3.49 | 5.94 | 32.01 | 0 |
| Predictions, one at a time | 250 | 440 | 2.21 | 2.71 | 3.46 | 0 |
| Predictions, ten concurrent | 1,000 | 731 | 12.61 | 20.89 | 29.11 | 0 |
| Search, five concurrent | 300 | 721 | 6.67 | 9.18 | 10.93 | 0 |

For the paced run, p95 including client scheduling delay was 7.04 ms.
The other rows are short bursts. Startup to first successful health response
took 2.48–2.87 seconds. Idle resident memory was 341–352 MiB, peaking at a
sampled 353 MiB during the paced test. Snapshot refresh can briefly hold two
catalogs and was not included in the peak. Start staging with one worker
and 1 GiB, then measure memory during refresh and cold startup.

The initial JS bundle was 93.79 kB gzip, CSS 5.77 kB and the lazy chart
library 121.90 kB. Local median first contentful paint across five fresh
browser contexts was 60 ms on Predictor and 44 ms on each other route.
These measurements exclude internet latency, proxy behavior and cloud limits.

## Dependency and repository checks

- Updated Vitest and jsdom. npm audit went from five development findings to
  zero. pip-audit found no known advisories in the fresh runtime and dev
  dependency set. pip check passed. The older local environment received
  pip, certifi and urllib3 updates. It still has a Pillow 13.0.0 finding
  (CVE-2026-137940, no patched version listed by the scanner) via matplotlib.
  Keep optional training tools out of the API image. Recheck before training.
- Tracked files and history were checked for common credential patterns and
  private key filenames. No matches were found. The scan was pattern based.
  Only example env files were tracked. Exclude local secrets, temporary files,
  raw data, virtual environments and development dependencies from images.
- Largest tracked file was a 9.3 MB experiment CSV. Keep the research reports
  in the repository and exclude unused experiments from the serving image.
  The API imports training utilities, so test startup after packaging.
  Legacy benchmark card CSS remains unused. No historical artifacts were removed.
- TestClient emitted a deprecation warning for httpx in the clean environment.
  Review the test client dependency on the next framework upgrade.

## Before public release

1. Serve the static React build behind HTTPS with SPA fallback for direct
   navigation. Proxy /api to a private FastAPI service on the same origin.
   Set CORS_ORIGINS explicitly. Check all routes and error responses through
   the real proxy. Add request size and rate limits at the edge.
2. Use managed PostgreSQL over verified TLS. The local Compose account is a
   superuser. Provision a separate read-only API role, a writer for ingestion
   and a migration role. Local read-only transactions were exercised using the
   local account. Verify actual role grants, backup and restore in staging.
3. Migrate and seed a staging database. Schedule a separate Saturday job
   running `python -m ingestion.update` with curl installed. The existing
   LaunchAgent starts local Docker and is unsuitable for a hosted worker.
   Monitor import failures, data age, refresh memory and API availability.
4. Run a remote load test, check cold starts and memory during refresh, then
   rehearse rollback of the app and matching model, metadata and report.
   Keep the local latency figures separate from AWS claims.
