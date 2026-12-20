# Expanded fighter snapshots

Phase 6.3.2 defines storage for 40 candidate inputs. The active API and weekly
job still use `phase1-six-differences-v1`. No v2 writer or model is enabled yet.

## Row identity and dates

The existing `feature_snapshots` primary key is `(fighter_id, as_of_date, feature_version)`.
Use `phase6-expanded-v2` for the expanded row. The two versions can coexist
on the same date. All 69 added columns are null on v1. A v2 writer supplies 39
additional inputs, including four direct features. PostgreSQL generates 30
stored values. Six original features complete the 40 candidates.

Include only results strictly before the snapshot day. For multiple fights on
one day, calculate all snapshots before updating any fighter. Streaks and
recent windows need actual chronological order when a same-day group straddles
a boundary. Flag unresolved order during aggregation and define a deterministic
policy before training. Never use database insertion order as a fight sequence.

## Physical attributes and experience (8)

The original columns supply `age_years`, `height_inches`, `reach_inches`,
`prior_fights`, `prior_win_rate` and `days_since_last_fight`. The win rate uses
`prior_wins` and decisive fights. The first prior appearance can be a draw or
no-contest, even when `prior_fights` is zero.

| Stored output | Formula |
|---|---|
| `age_squared_centered` | (age_years − 30)² |
| `octagon_minutes` | fight_seconds / 60 |

The model will subtract the two centered squares. A missing birth date leaves
both age fields null. `prior_appearances` counts all bouts. `fight_seconds`
includes partial final rounds and overtime, excluding breaks. `stats_seconds`
includes only measured fighting time with both fighters' round statistics.
Use stats from those same rounds for offense and defense totals.

## Significant striking (9)

All striking measures below use significant strikes. Per-minute rates multiply
counts by 60 and divide by `stats_seconds`. Per-15-minute rates use 900 instead.

| Stored output | Counts or formula |
|---|---|
| `sig_strikes_landed_per_min` | sig_strikes_landed per minute |
| `sig_strikes_absorbed_per_min` | sig_strikes_absorbed per minute |
| `sig_strike_differential` | landed minus absorbed per minute |
| `sig_strike_accuracy` | sig_strikes_landed / sig_strikes_attempted |
| `sig_strike_defense` | 1 − sig_strikes_absorbed / sig_strikes_faced |
| `knockdowns_per_15` | knockdowns per 15 minutes |
| `knockdowns_suffered_per_15` | knockdowns_suffered per 15 minutes |
| `sig_strikes_attempted_per_min` | sig_strikes_attempted per minute |
| `head_strike_accuracy` | head_landed / head_attempted |

## Grappling (8)

| Stored output | Counts or formula |
|---|---|
| `takedowns_per_15` | takedowns_landed per 15 minutes |
| `takedown_attempts_per_15` | takedowns_attempted per 15 minutes |
| `takedown_accuracy` | takedowns_landed / takedowns_attempted |
| `takedown_defense` | 1 − takedowns_conceded / takedowns_faced |
| `control_fraction` | control_seconds / control_measured_seconds |
| `control_differential` | (control_seconds − opponent_control_seconds) / control_measured_seconds |
| `submission_attempts_per_15` | submission_attempts per 15 minutes |
| `reversals_per_15` | reversals per 15 minutes |

Control totals and their exposure must cover exactly the rounds where **both**
control clocks are known. No measured time gives a null rate. A measured round
with zero control contributes its duration and zero control seconds.

## Recent form (7)

| Output | Definition |
|---|---|
| `last_3_win_rate` | last_3_wins / min(3, prior_fights) |
| `last_5_win_rate` | last_5_wins / min(5, prior_fights) |
| `win_streak`, `loss_streak` | Two direct integer counts over decisive results |
| `last_3_sig_differential` | 60 × (last_3_sig_landed − last_3_sig_absorbed) / last_3_stats_seconds |
| `last_3_takedown_defense` | 1 − last_3_takedowns_conceded / last_3_takedowns_faced |
| `fights_last_365_days` | Direct appearance count in [as_of_date − 365 days, as_of_date) |

Use up to three previous appearances for performance, counting only measured
rounds within that window. Record-result windows use decisive outcomes only.

## Finishing and durability (6)

| Stored output | Formula |
|---|---|
| `ko_win_rate` | ko_wins / prior_fights |
| `submission_win_rate` | submission_wins / prior_fights |
| `finish_rate` | (ko_wins + submission_wins) / prior_fights |
| `ko_loss_rate` | ko_losses / prior_fights |
| `submission_loss_rate` | submission_losses / prior_fights |
| `avg_fight_seconds` | fight_seconds / prior_appearances |

Keep `doctor_stoppage_wins` and `doctor_stoppage_losses` separate. Neither doctor
stoppages nor disqualifications enter the finish numerators in this design.

## Ratings (2)

`elo_rating` is a direct pre-fight rating, initialized to 1500 for debutants.
`avg_opponent_elo` divides `opponent_elo_sum` by `rated_opponents`. Use each
opponent's rating immediately before the event. Count repeat meetings separately.

## Types, smoothing and rollout

- Inputs are 37 integers and two double-precision values (Elo and opponent Elo
  sum). All 30 generated values are double precision. Supply observed totals
  only. A zero denominator produces SQL NULL. A zero numerator with a positive
  denominator produces a real zero for an accuracy or occurrence rate.
- Later, smooth individual fighter rates before subtraction. For a proportion,
  use (successes + prior strength × prior mean) / (attempts + prior strength).
  Estimate priors without future outcomes, fit tuning parameters on training folds
  only and reuse the chosen policy at inference. Keep raw totals for retuning.
- Use imputation and optional PCA in the fitted ML pipeline. No PCA components,
  fitted priors or matchup differences belong in this table.
- Alembic revision `6f3b20ea915d` expands the table. Plan for an exclusive table
  lock during the rewrite. Apply before writing v2. The downgrade refuses to
  discard populated v2 snapshots. Existing v1 readers and writers can run
  before and after the migration.
- A future v2 writer should pass only writable fields to the batch upsert, in
  separate batches from v1. Generated values are recalculated on updates.
