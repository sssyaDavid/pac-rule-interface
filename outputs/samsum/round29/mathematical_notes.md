# Round 29 Mathematical Notes

This note separates proved properties, numerically verified properties, empirical observations, and unproved hypotheses. A low empirical attack success rate is not treated as a PAC Privacy guarantee.

## Threat model and budget

The secret is the session world `S`, uniform on 128 complementary worlds. The observer information `F` includes the public candidate pool, encoder, and the finite world construction. The main membership-inference success upper bound is 60%. The session information budget is

`B = ln(2) - h(0.60) = 0.02013551355068882` nats.

This is not a differential-privacy epsilon. Uniform allocation uses `b = B/T` with `T = 100`.

## Proved properties

1. **Inner-product ranking after exact candidate projection.** Let `c_bar` be the candidate mean and `P` the orthogonal projector onto `span{c_j - c_bar}`. For any vector `m`,
   `<m, c_i> - <m, c_j> = <P m, c_i - c_j>`.
   Therefore `argmax_j <m, c_j> = argmax_j <P m, c_j>` whenever the maximizer is unique, and the same maximizer set is preserved under ties if ties are broken by index after computing the same scores.

2. **Original PAC noise formula.** If `C` has positive eigenvalues `lambda_i` on its support and the noise is diagonal in that eigenbasis with
   `sigma_i^2 = sqrt(lambda_i) * sum_j sqrt(lambda_j) / (2b)`,
   then `0.5 * sum_i lambda_i / sigma_i^2 = b`. This is the Round 27/28 calibration written in covariance form.

3. **Weighted closed form on a positive-definite reduced problem.** On the support of `C`, if `W_r` is positive definite, the change of variables `S = W_r^{1/2} Sigma_r W_r^{1/2}` turns
   `min Tr(W_r Sigma_r)` subject to `0.5 Tr(C_r Sigma_r^{-1}) <= b`
   into the original PAC problem for covariance `A = W_r^{1/2} C_r W_r^{1/2}`. The optimizer is
   `S* = Tr(A^{1/2})/(2b) * A^{1/2}`,
   hence
   `Sigma_r = Tr(A^{1/2})/(2b) * W_r^{-1/2} A^{1/2} W_r^{-1/2}`.
   When `W = I` and `eta = 0`, this recovers the original mean-embedding calibration on the same support.

4. **Static session composition.** If each query mechanism is fixed in advance as `P(J_t | S, F)` and, given `(S, F)`, the query outputs are conditionally independent, then
   `I(S; J_1, ..., J_T | F) <= sum_t I(S; J_t | F)`.
   If every query satisfies `I(S; J_t | F) <= b_t` and `sum_t b_t <= B`, the session bound holds. Static Gaussian releases with independent noise and static discrete channels satisfy the conditional-independence premise. Posterior-adaptive mechanisms do not use this premise; they must account for conditional mutual information after each release.

5. **Independent-world control.** If an alternate world `S'` is drawn independently of the true world `S` from the same prior, and the released candidate is the noiseless ESA selection of `S'`, then `I(S; J | F) = 0`. The marginal distribution of the released candidate equals the marginal distribution of non-private ESA, so the expected ROUGE-L equals the world-averaged non-private ESA ROUGE-L. The human reference does not depend on `S`.

6. **Zero-information discrete channel.** Any channel with `q(j|s) = q(j)` has `I(S; J) = 0`. The utility-maximizing zero-MI channel puts all mass on a maximizer of expected utility.

## Numerically verified properties

These are checked by unit tests and `math_checks.json`:

- original and decision-aware calibrations satisfy the computed information bound up to a small numerical tolerance;
- `W = I` recovers the original noise covariance on a random problem;
- the closed-form decision-aware solution matches a CVXPY solution on small positive-definite matrices;
- exact candidate projection preserves noiseless ranking on cached queries;
- the discrete optimizer returns a feasible channel on small random utilities and is compared with CVXPY;
- zero budget does not divide by zero.

Support containment is enforced by calibrating only on the numerical support of the representation covariance and adding noise only in that subspace. Posterior vectors used by dynamic PAC are renormalized after each update.

## Empirical observations

Empirical ROUGE, fidelity, regret, and correlations are recorded in the Round 29 outputs. They describe this already-viewed 100-query set. They do not prove a privacy theorem.

## Unproved hypotheses

- Minimizing embedding noise energy minimizes candidate-selection regret.
- A never-winning candidate can be optimal under a tight privacy constraint because it compromises across worlds.
- Decision-aware or projection calibration improves utility relative to mean-embedding PAC.
- Offline budget allocation computed on the full session query set transfers to unknown future queries.

## Methods without a certified bound

Public centroid, public greedy, public random, non-private ESA, and DP-ESA are diagnostic or reference methods. DP-ESA is not entered into the same-PAC-budget theoretical comparison. Actual-world-independent controls may use the teacher cache, but they are not public-only baselines.
