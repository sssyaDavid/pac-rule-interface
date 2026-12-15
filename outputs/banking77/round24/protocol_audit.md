# Round 24 protocol audit of Round 23 caches

Round 23 outputs were read only. Corrected or recomputed numbers live under Round 24.

- Fingerprint match: True
- Total cached records: 800 (800 cached query-setting records = 8 jobs x 100 development queries. Each Setting D record stores public/private teachers plus D1/D5/D6/D7.)
- D_rule_0.5 records: 100
- Remap matches seed 42 / fraction 0.5: True
- Gold labels equal remapped originals: True
- Teacher lists complete (8/8/8/8): True
- Public/private demo overlap free: True
- Label tokenization file present: True
- Worlds at 50%: 70 (exact C(8,4), not 128)
- Default tie-break: lowest_index; sensitive queries: 9
- Cross-setting directories isolated: True
- Membership does not change gold: True
- Official test split opened: False
- Record-level privacy claimed: False

## Recomputed D rule_0.5

- Public majority: 21.00%
- Private majority: 25.00%
- Replacement 50%: 23.56%
- Private gain: +4.00 pp [+1.00, +8.00]
- Replacement gain: +2.56 pp

## CPU diagnostics

- Updated-class private/public: 0.0% / 0.0%
- Unchanged-class private/public: 50.0% / 42.0%
- Correction / regression: 4 / 0
- Consensus rate: 79.0%; disputed: 21
- Mean private/public vote margin: 5.870 / 6.080
- Mean private predictive entropy: 1.924

## Why a 50% rule update yields only about 4 pp

A 50% synthetic rule update remaps 5 of 10 classes, so a naive expectation is a large accuracy jump on updated labels. In the Round 23 D_rule_0.5 cache, updated-class private accuracy is 0.0% and public accuracy is 0.0% (gain +0.00 pp). Unchanged-class private/public accuracies are 50.0% / 42.0% (gain +8.00 pp). The observed +4.00 pp private gain is therefore concentrated on a handful of query-level corrections (4 public-wrong/private-right, 0 regressions) rather than successful adaptation of the remapped classes. Absolute accuracy stays low because old-rule public teachers and even updated-rule private teachers often fail to emit the remapped gold label. Tie-break sensitivity is 9 queries; high-index tie private gain is +1.00 pp.

## Errors

- None.

## Warnings

- None.
