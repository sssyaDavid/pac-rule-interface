# Round 21 protocol audit

## Scope

This audit covers Rounds 16–20 and the caches actually present on `sleep1`. It distinguishes a persistent teacher identity from a slot that is reused while its underlying demonstrations change. No final test split was opened for Round 21.

## Main finding: Round 18/19 do not implement persistent session membership

`samsum/run_samsum_table4_llama31.py::generate_query()` initializes
`np.random.default_rng([args.seed, index])` and samples a new set of 800 demonstration records for every query. The same 128-by-200 mask is then reused at every query.

Consequences:

1. Teacher groups are disjoint within one query, but are not fixed across queries.
2. Mask column `j` means “slot j” rather than one persistent demonstration group.
3. The protected object in the generated transcript is therefore a sequence of query-specific groups occupying one slot, not membership of one fixed group or record across the session.
4. The reported Round 18/19 “session-level teacher-group membership” interpretation is not supported by those caches. Their utility tables remain valid for the generated conditions, but their matched 60% membership-risk rows require rerunning with persistent groups before being used as session-level privacy evidence.
5. Round 19 inherits the same identity problem because it consumes the Round 18 teacher cache and masks.

The new `samsum/fixed_teacher_groups.py` creates disjoint persistent groups, stores stable record IDs, validates a dataset fingerprint, and creates reproducible balanced complementary masks. Old Round 18 caches are not relabeled as fixed-group caches.

## Round-by-round membership definition

- **Round 16:** fixed SAMSum private and public demonstration groups are selected once in `dataset()` and reused for all 64 development queries. A mask bit identifies adoption of the same private group instead of the corresponding public replacement group throughout the session. Protected unit: persistent four-record demonstration group.
- **Round 17:** consumes a numerical cache derived from the Round 16 fixed groups, so its intended slot identities are persistent. Protected unit: the same persistent four-record group. Its fixed-query simulation intervals are not query-generalization intervals. The extant consolidated cache lacks IDs and provenance hashes, so this identity is supported by the producing experiment design but cannot be independently authenticated from that NPZ alone.
- **Round 18:** query-specific four-record groups are resampled in `generate_query()`. Protected unit in code: slot trajectory, not a persistent teacher group. The phrase “fixed group” only holds within a query.
- **Round 19:** inherits Round 18's query-specific groups. Its utility comparison is usable; the session-level membership interpretation is not.
- **Round 20:** DialogSum private groups and SAMSum replacement groups are selected once in `fixed_inputs()`, recorded in `manifest.json`, and reused for all 100 validation queries. Protected unit: persistent four-record demonstration group. Its complementary worlds have 50% column marginals but, unlike Round 16, do not require exactly 16 private slots in each row.

## Data separation and leakage

### Round 16/17

- SAMSum train dialogues matching any SAMSum test dialogue are removed.
- The deduplicated remaining train pool is permuted once and split into disjoint private and public halves.
- Private groups, public replacement groups, and the four public prompt demonstrations occupy disjoint positions.
- Development uses SAMSum test indices 0–63. The configured held-out range starts at 96 and was never generated because the headroom gate failed.
- Candidate generation and all deployable selectors are reference-free. Reference summaries are used only for ROUGE evaluation and the explicitly labeled oracle.
- Public candidate centroid and public-teacher methods do not depend on the realized private world.
- `consensus_then_public` depends on the set of all configured worlds, but not on the realized world; it is therefore a world-independent release for this finite prior.
- Round 16's `frozen.json` binds CLI arguments but not the contents of model/data files at those paths. Reusing the same paths with changed contents could bypass its configuration guard.
- Round 17's “Gaussian DP–ESA” is a finite-world, matched membership-success baseline, not a conventional worst-case `(epsilon, delta)`-DP guarantee; reports should use the more precise label.

### Round 18/19

- SAMSum train/test exact normalized-dialogue overlap is removed.
- The 800 records sampled for one query are disjoint within that query.
- Groups are resampled across queries and group IDs are not saved, which prevents identity validation.
- The 100 randomly selected SAMSum test queries overlap Round 16 development on 13 indices, Round 12's 32–95 range on 13 indices, and Round 16's planned 96–395 holdout range on 38 indices. These queries are already part of model-selection history and must not be described as a fresh final test.
- Candidate generation does not use references. References are used only for scoring.
- Round 19 uses the same queries and teacher text as Round 18, so it is not an independent replication.
- Round 18's `direct_4shot` is the world expectation over generated four-shot groups, not one direct four-shot output. Its matched 60% Gaussian row is a finite-world matched baseline rather than ordinary `(epsilon, delta)`-DP.
- Round 19 accepts cached per-query results by ID without binding source text/prompt/output hashes into its configuration. Standard fixed-query rows remain descriptive, but cache provenance is weak.

### Round 20

- DialogSum validation queries are excluded from the DialogSum private training pool.
- SAMSum public demonstrations are filtered against both DialogSum validation queries and the retained DialogSum training dialogues by normalized exact dialogue.
- Within each source pool, groups are sampled without replacement. The 32 private groups, 32 replacement groups, and four public prompt examples are disjoint.
- DialogSum test is not loaded by the experiment and remains unopened.
- `manifest.json` stores query IDs, persistent group IDs, masks, and a digest of selected inputs. It does not store a fingerprint of each complete source dataset; the new fixed-group utility adds that capability for future runs.
- Candidate generation and deployable aggregation do not use references. The candidate oracle and best-teacher oracle are diagnostics only.
- `complementary_worlds()` creates adjacent complements and balanced column marginals, but does not enforce balanced rows. In the saved 512 worlds, a row contains 7–25 private slots and only 46 worlds contain exactly 16. Round 20 and Round 21 results are valid for this saved prior, not for Round 16's exactly half-private world design.

## Cache compatibility

- Round 16 text cache: 64 design JSON files plus 64 internal generation caches. Each design file has one dialogue, one reference, 32 private outputs, 32 replacement outputs, 100 zero-prompt candidates, and 100 public-few-shot candidates.
- Round 16 embeddings: four encoder caches per query. Round 21 uses only the unique 384-dimensional MiniLM cache per query.
- Round 20 text cache: 100 JSON files. Each has 32 private outputs, 32 replacement outputs, 100 formatted-zero candidates, and 100 public-few-shot candidates.
- Round 20 has no historical embedding cache. Round 21 builds a fingerprinted MiniLM cache from the existing text without running Llama.
- Round 18 has 100 text caches with 200 teacher outputs and 100 candidates, but no persistent group IDs. It is excluded from the main Round 21 private-membership diagnosis.
- Round 17 additionally provides `replacement_eval.npz` with persisted arrays: masks `(128,32)`, private/replacement embeddings `(64,32,384)`, candidates `(64,100,384)`, and ROUGE `(64,100,3)`. It contains no query IDs, group IDs, model/encoder identity, data hash, references, or generation configuration; its SHA-256 is `68b355534535dabaa2aef6d9c7da9e1b21c33979d68b9c16c8feb18258719c58`. Round 21 uses the equivalent Round 16 per-query caches because the text-based methods also need teacher and candidate strings.
- The Round 12 anchored holdout and Round 18/19 sampled-test artifacts are explicitly excluded from Round 21 development. Partial calibration, smoke, and opaque generation caches are also excluded.
- DialogSum embedding caches are keyed by the actual teacher/candidate text and encoder identity. BERTScore caches are keyed by teacher text, candidate text, and reference, while the output-directory configuration guard fixes the BERTScore model and layer count. A text or configuration mismatch raises an error rather than silently reusing results.

## Candidate-pool anchor limitation

The requested nested-pool analysis says to retain the zero-shot candidate. In the usable Round 16 and Round 20 public-few-shot pools, candidate 0 is not plain zero-shot:

- Round 16 candidate 0 is the first sampled public-few-shot candidate.
- Round 20 candidate 0 is the greedy public-few-shot candidate.

Round 21 preserves candidate 0 and uses a fixed per-query permutation for the remaining candidates, but labels this as an anchor rather than incorrectly calling it zero-shot. Plain zero-shot is reported as an external baseline.

## Historical rerun decision

- **Must rerun for session-level membership claims:** Round 18 matched 60% DP/PAC rows and Round 19 matched 60% JEM/PAC rows.
- **No identity rerun required:** Rounds 16 and 20. Round 20 needs an additional rerun only if the intended prior was exactly half-private per world.
- **Re-export and rerun numerical analysis for provenance:** Round 17 should be rerun from a manifest-bearing cache. Existing authenticated Round 16 text/embeddings can avoid Llama regeneration.
- **Utility-only numbers remain descriptive:** Round 18's six Table-4-style conditions and Round 19's aggregation utility can remain as generated, with the fixed-group/session-level privacy limitation stated.
- **Do not reopen historical final-test ranges:** Round 21 uses only Round 16's already-designated development cache and Round 20's validation cache.
