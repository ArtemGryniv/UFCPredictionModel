# Division changes and hypothetical matchups

Run `python -m training.weight` with local PostgreSQL available. The query
reads only fights before January 1, 2026. The development data contained
8,504 bouts and 2,649 fighters. The 2026 evaluation data was excluded.

## How often did fighters switch divisions?

Count consecutive UFC appearances by the same fighter. Both dates must have
one appearance for that fighter and both labels must identify standard
divisions on the same men's or women's ladder. A catchweight, openweight,
ambiguous date or unknown label breaks the sequence. Title and tournament
labels with a recognized division count. This compares division names using
a fixed ordering across eras. It cannot recover measured fight-night weights,
changes in historical weight limits or intervening fights outside the UFC.

Of 14,359 possible consecutive pairs, 13,902 met these criteria. Of 2,187
fighters with at least one comparable pair, 770 changed division at least once.

| Change | Appearances | Wins | Losses | Draws or NC | Win rate in decisive fights |
|---|---:|---:|---:|---:|---:|
| Down two | 30 | 10 | 19 | 1 | 34.5% |
| Down one | 729 | 365 | 347 | 17 | 51.3% |
| Same | 12,663 | 6,339 | 6,103 | 221 | 50.9% |
| Up one | 473 | 239 | 225 | 9 | 51.5% |
| Up two | 7 | 2 | 5 | 0 | 28.6% |
| Three or more either way | 0 | 0 | 0 | 0 | — |

A single fight can contribute two transitions. Of 1,239 changes, 1,202
(97.0%) were one step. Two-step moves included Conor McGregor's featherweight
to welterweight jump in March 2016. Fighters and matchups are selected, so
these descriptive win rates cannot isolate the effect of moving divisions.

## Do opponents' prior divisions predict the winner?

For each decisive bout with a comparable transition for both participants,
compare their immediately preceding divisions. Count each fight once.

| Gap | Bouts | Wins by fighter from heavier division |
|---|---:|---:|
| 0 | 5,152 | — |
| 1 | 818 | 411 (50.2%) |
| 2 | 33 | 12 (36.4%) |
| 3 | 1 | 0 |
| 4 or more | 0 | — |

The only three-step example was Ildemar Alcantara vs. Richardson Moreira
on January 31, 2015. Their previous bouts were at welterweight and
heavyweight respectively. Both competed at middleweight when they met.
A large gap in previous divisions can therefore overstate the mismatch.

## Original research recommendation

Keep automatic adjustments off. Two steps is a useful threshold for a
warning about limited evidence. Neither threshold supports a calibrated
bonus for the heavier fighter. A five-step matchup lies outside this sample.

For offline sensitivity tests, `weight_adjustment.adjust_probability` accepts
fighter A's probability and two explicit division labels. It adds
`sign(gap) × strength × s² / (9 + s²)` to A's log odds, where
`s = max(0, abs(gap) - threshold + 1)`. At three steps the shift reaches
half its maximum magnitude. Larger gaps have diminishing influence.
Threshold can be 2 or 3. Strength defaults to zero. Unknown or incompatible
divisions leave the input unchanged. Swapping fighters reverses the shift.
## Phase 7.8 simulator

The live simulator explicitly chooses a maximum shift of 2 and threshold 2 for
hypothetical fights. It displays the unadjusted probabilities and warns
that the adjustment is a manual assumption. The 48-feature pipeline and
reported evaluation scores exclude this rule. The simulator looks back
to the last standard division, even across catchweight or openweight bouts.
The transition study above uses immediately consecutive appearances only.
