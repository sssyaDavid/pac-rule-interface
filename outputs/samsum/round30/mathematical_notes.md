# Round 30 Mathematical Notes

The secret is the session world `S`, uniform on 128 worlds. Observer information `F` includes the public candidates, the finite world construction, and the initial prior. The main membership bound is 60%, with session budget `B = ln(2) - h(0.60)`. This is not a DP epsilon.

## Proposition 1. Privacy preservation under Bayesian post-processing

Assumption: the decoder `D_t` is a function of the already released protected observations `Y_{1:t}` and `F` only.

Then `J_t = D_t(Y_{1:t}, F)` is a post-processing of `Y_{1:t}`. By the data-processing inequality,

`I(S; J_t | F) <= I(S; Y_{1:t} | F)`.

Bayesian MAP, history-only MAP, Semantic MBR, and posterior expected ESA utility satisfy this assumption if they do not read the true world, the reference summary, or future releases. Post-processing does not create a new privacy proof for the original Gaussian release; it preserves the existing PAC accounting of `Y`.

The proposition does not say that the decoded candidate has the same distribution as the noisy argmax.

## Proposition 2. Bayesian MAP and candidate recovery

Assumption: the posterior `p(s | Y_{1:t}, F)` is the correctly specified posterior under the PAC mechanism, and the target is the noiseless winner `J^*(S)`.

The posterior probability that candidate `j` is the noiseless winner is

`q(j) = sum_s p(s | Y_{1:t}, F) 1[j_t(s) = j]`.

Any decoder that outputs `argmax_j q(j)` maximizes the posterior probability of recovering `J^*`. Therefore its conditional expected 0-1 accuracy is at least that of any other decoder that observes the same `(Y_{1:t}, F)`, including raw noisy argmax and a prior-only modal decision.

This optimality is for recovering the noiseless ESA candidate. It does not imply optimality for ROUGE-L, because the human reference is not the ESA winner.

If the Gaussian likelihood used by the implementation is only an approximation after numerical repairs, the MAP claim is conditional on that implemented posterior.

## Proposition 3. Semantic MBR

Assumption: the loss of returning candidate `i` is `L(i, j) = 1 - K(i, j)`, or any loss that is an affine transform of `-K(i, j)`, and `q` is the posterior winner distribution.

Then

`E[L(i, J^*) | Y, F] = 1 - sum_j q(j) K(i, j)`.

Minimizing posterior expected semantic loss is exactly Semantic MBR:

`argmax_i sum_j q(j) K(i, j)`.

This is optimal for the specified semantic loss on the specified candidate set. It is not automatically optimal for teacher-alignment regret or ROUGE-L.

## Proposition 4. Adaptive budget composition

Assumption: each query budget `b_t` is a function of `F` and the initial prior only, `b_t >= 0`, and `sum_t b_t <= B`. Each dynamic PAC step with a positive allocated budget is charged at most `b_t` under the repository's Gaussian PAC accounting, and a constant query is charged 0.

The original dynamic PAC analysis charges the allocated per-query budget and updates the posterior. Because the schedule is fixed before seeing `S`, the session bound remains `sum_t b_t <= B`.

This note does not claim that the allocated budget equals the realized mutual information.

A non-constant query with zero allocated budget must not release the true winner. Round 30 falls back to a history-only decision in that case.

## Proposition 5. Value of the current privatized observation

Define

`Delta_t = E[max_j P(J_t^* = j | Y_{1:t}, F)] - E[max_j P(J_t^* = j | Y_{1:t-1}, F)]`.

Non-negativity: the Bayes accuracy given a larger observation sigma-field cannot be smaller than the Bayes accuracy given a sub-sigma-field, in expectation. Observing `Y_t` cannot reduce the expected MAP recovery probability relative to history only.

A general tight upper bound in terms of `I(S; Y_t | Y_{1:t-1}, F)` is not proved here. Mutual information can be positive while the MAP decision is unchanged, so information gain and decision gain are different quantities. No unproved inequality is claimed.

## What is not proved

- Decision-fidelity optimality does not imply ROUGE-L optimality.
- Semantic MBR optimality does not imply teacher-alignment optimality.
- Empirical fidelity gains are not a substitute for the PAC accounting of the Gaussian release.
