# UFC feature data audit

Recorded bouts from 1993-11-12 through 2026-12-12. Coverage refers to imported data. Excluded source bouts can make a fighter appear to debut later.

## Round and duration coverage

- 9,009 of 9,032 bouts have both fighters in every recorded round.
- 42,406 of 42,456 expected fighter-round rows are present.
- 8,822 bouts have all measurements. Missing control is unknown, not zero.
- 9,032 elapsed times are calculable from the round schedule and final clock. Time between rounds is excluded. This checks internal consistency, not the official record.

| Year | Bouts | Complete rounds | Fighter-round rows | Missing control values |
|---|---:|---:|---:|---:|
| 1993 | 8 | 8 | 16 | 16 |
| 1994 | 31 | 29 | 58 | 58 |
| 1995 | 40 | 34 | 74 | 74 |
| 1996 | 43 | 36 | 78 | 78 |
| 1997 | 41 | 37 | 92 | 92 |
| 1998 | 25 | 21 | 60 | 60 |
| 1999 | 44 | 44 | 158 | 66 |
| 2000 | 43 | 43 | 182 | 0 |
| 2001 | 40 | 40 | 184 | 0 |
| 2002 | 53 | 53 | 232 | 0 |
| 2003 | 41 | 41 | 176 | 0 |
| 2004 | 39 | 39 | 146 | 0 |
| 2005 | 80 | 80 | 308 | 0 |
| 2006 | 158 | 158 | 640 | 0 |
| 2007 | 171 | 171 | 724 | 0 |
| 2008 | 201 | 201 | 834 | 0 |
| 2009 | 215 | 215 | 960 | 0 |
| 2010 | 253 | 253 | 1220 | 0 |
| 2011 | 300 | 300 | 1396 | 0 |
| 2012 | 341 | 341 | 1576 | 0 |
| 2013 | 386 | 386 | 1800 | 0 |
| 2014 | 503 | 503 | 2402 | 0 |
| 2015 | 473 | 473 | 2256 | 0 |
| 2016 | 493 | 493 | 2418 | 0 |
| 2017 | 457 | 457 | 2220 | 0 |
| 2018 | 474 | 474 | 2300 | 0 |
| 2019 | 516 | 516 | 2546 | 0 |
| 2020 | 456 | 456 | 2228 | 0 |
| 2021 | 509 | 509 | 2540 | 0 |
| 2022 | 511 | 511 | 2476 | 0 |
| 2023 | 520 | 520 | 2496 | 0 |
| 2024 | 517 | 517 | 2652 | 0 |
| 2025 | 522 | 522 | 2494 | 0 |
| 2026 | 528 | 528 | 2464 | 0 |

## Missing measurements and consistency

- control_seconds missing in 444 recorded rows.
- Zero takedown attempts in 19,771 rows and zero significant strike attempts in 216.
- Checks cover negative counts, landed versus attempted, significant versus total, strike breakdowns, elapsed time and individual and combined control.
- No inconsistencies detected in the recorded values.

## Experience before a bout

Debut means no earlier recorded appearance. History counts exclude all same-day outcomes. Wins and losses count toward form. Draws and no-contests count toward experience.

| Scope | Decisive fights | Any debut | Both debut | Both with 3+ prior decisive | Both with 5+ prior decisive |
|---|---:|---:|---:|---:|---:|
| All dates | 8874 | 2240 | 541 | 3954 | 2527 |
| Development | 8353 | 2135 | 520 | 3670 | 2330 |

Decisive results include disqualifications.

At dataset end, 1,889 of 2,776 fighters have at least three decisive results and 1,283 have five or more.

## Development coverage for both fighters

Decisive bouts before 2026-01-01. Accuracy and defense require at least one recorded attempt across earlier bouts. This is a minimum, not a reliability threshold.

| Available inputs | Bouts | Share |
|---|---:|---:|
| known age | 8,148 | 97.5% |
| takedown accuracy | 5,153 | 61.7% |
| takedown defense | 5,383 | 64.4% |
| striking accuracy | 6,202 | 74.2% |
| striking defense | 6,206 | 74.3% |
| any control history | 6,146 | 73.6% |
| full control history | 6,007 | 71.9% |
| both experienced | 6,218 | 74.4% |

## Recorded methods by outcome

| Outcome | Method | Bouts |
|---|---|---:|
| DECISIVE | DQ | 23 |
| DECISIVE | Decision - Majority | 66 |
| DECISIVE | Decision - Split | 824 |
| DECISIVE | Decision - Unanimous | 3232 |
| DECISIVE | KO/TKO | 2883 |
| DECISIVE | Submission | 1746 |
| DECISIVE | TKO - Doctor's Stoppage | 100 |
| DRAW | Decision - Majority | 40 |
| DRAW | Decision - Split | 17 |
| DRAW | Decision - Unanimous | 7 |
| DRAW | Other | 2 |
| DRAW | Overturned | 1 |
| NO_CONTEST | Could Not Continue | 34 |
| NO_CONTEST | Overturned | 57 |

## Recommendations for feature design

- Retain short histories and track the sample size. Test smoothing within training folds.
- Aggregate counts before dividing. Distinguish zero attempts from unavailable measurements.
- Use only measured rounds for control-time denominators. Include partial final rounds.
- Keep doctor stoppages and disqualifications separate until a finish policy is chosen.
- For streaks and Elo, calculate pre-day values before updating any same-day results.

The accompanying audit.json lists time formats, field counts and affected bout IDs.
