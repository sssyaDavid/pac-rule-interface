# Round 31 Mathematical Notes

Natural logarithms are used throughout. The session budget is `B = ln(2) - h(0.60)`. This is not a DP epsilon.

## Proposition 1. Bayesian MAP optimality

Let `J*` be the noiseless winner and `q(j) = P(J* = j | Y_{1:t}, F)`. Any decoder that outputs `argmax_j q(j)` maximizes the posterior probability of recovering `J*`. This is optimality for 0-1 winner recovery only. It does not imply ROUGE-L optimality. Round 31 does not claim that a modified score beats exact MAP on this 0-1 objective.

## Proposition 2. Non-negative value of information

Let `A(Y_{1:t}) = max_j P(J* = j | Y_{1:t}, F)`. The Bayes accuracy given a larger sigma-field has expectation at least as large as the Bayes accuracy given a sub-sigma-field. Therefore

`Delta_t = E[A(Y_{1:t})] - E[A(Y_{1:t-1})] >= 0`.

The equivalent estimator `max_j q_new(j) - q_new(a_prior)` is non-negative on every realization, because `max_j q_new(j) >= q_new(a_prior)`.

## Proposition 3. Information-constrained decision improvement

Assumptions:
- the implemented posterior is the posterior of the released observation;
- `q` is the pushforward of the world posterior through the winner map;
- the PAC step satisfies `I(S; Y_t | Y_{1:t-1}, F) <= b_t`;
- mutual information and KL use natural logarithms.

Facts used:
- `|max p - max r| <= TV(p, r)`;
- TV cannot increase under the winner map, so `TV(q_new, q_old) <= TV(p_new, p_old)`;
- Pinsker: `TV(p_new, p_old) <= sqrt(KL(p_new || p_old) / 2)`;
- `E[KL(p_new || p_old) | history] = I(S; Y_t | history)`;
- Jensen: `E[sqrt(KL/2)] <= sqrt(E[KL]/2)`.

Therefore `Delta_t <= sqrt(b_t / 2)`.

If `b_t` is a random function of protected history, the same argument is applied conditionally on that history, and the unconditional bound uses the conditional budget. If only `E[b_t]` is controlled, Jensen gives `E[Delta_t] <= sqrt(E[b_t] / 2)` only after the square-root step is handled conditionally; the implementation uses a static budget, so this random-budget case is not required for the main experiment.

This bound can be loose. It is an upper bound, not a prediction of the realized gain.

## Proposition 4. Session length bound

For uniform allocation, `b_t = B / T`, so `Delta_t <= sqrt(B / (2T))`. For a general static allocation, the average one-step gain satisfies

`(1/T) sum_t Delta_t <= (1/T) sum_t sqrt(b_t / 2)`.

This bounds the extra gain from the current observation. It does not bound the cumulative gain of the whole history relative to the initial prior.

## Proposition 5. Decision margin stability

Let `m = q(a) - q(b)` be the gap between the top two prior winner probabilities, with `a` the prior MAP. If the posterior winner distribution `q_new` satisfies `TV(q_new, q) < m/2`, then the MAP decision cannot change. Indeed, each coordinate can move by less than `m/2`, so `q_new(a)` remains strictly larger than `q_new(b)` and every other coordinate.

Combining with Pinsker, a sufficient condition for decision stability is `sqrt(KL/2) < m/2`, or `KL < m^2 / 2`. This is sufficient, not necessary. A small margin makes a decision change possible, but it does not imply high VOI.

## Proposition 6. Bayesian semantic risk reduction

Semantic loss `L(i,j) = 1 - K(i,j)` is bounded in `[0, 2]` for cosine similarity in `[-1, 1]`, and in `[0, 1]` when similarities are non-negative. The Bayes risk `R(q) = min_i sum_j q(j) L(i,j)` is the minimum of linear functions of `q`, hence concave in `q`. Observing more information cannot increase the expected Bayes risk of the optimal action. This is the semantic analogue of Proposition 2.

A budget upper bound follows from the same TV argument if the risk functional is Lipschitz in TV. For loss in `[0, 1]`, `|R(q) - R(r)| <= TV(q, r)`, so the expected risk reduction from one observation is at most `sqrt(b_t / 2)` under the assumptions of Proposition 3. This bound is for semantic Bayes risk, not for ROUGE-L.

## Proposition 7. Privacy preservation

If each budget `b_t` is a function of `F` only, `b_t >= 0`, and `sum_t b_t <= B`, the static VOI, margin, entropy, and DP allocations preserve the session information bound already used by dynamic One-hot PAC.

A dynamic allocation may depend on protected history `Y_{1:t-1}` and `F`, but not on the true world. If every realized path satisfies the stepwise conditional budget and the path sum is at most `B`, the session bound remains valid. Round 31's implemented P6 allocation is static and fixed-workload. A fully dynamic cross-query allocator was not required for the main result and is not claimed.

## Approximation

The P5 objective sums single-query VOI values estimated at the initial prior. Later queries in a real session see a history-dependent posterior, so the sum is an approximation to session-level decision utility.
