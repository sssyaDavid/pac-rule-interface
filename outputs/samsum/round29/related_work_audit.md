# Round 29 Related-Work Audit

Network verification status is recorded per item. Unverified bibliographic details are marked. No citation is invented beyond the sources named in the Round 29 request and papers already used by earlier rounds of this repository.

## 1. Wu et al., ICLR 2024 — Privacy-Preserving In-Context Learning for Large Language Models

- Existing method: DP-ESA releases a noised aggregate of private teacher embeddings and selects a public candidate.
- Difference in Round 29: DP-ESA is a reference only. The certified comparison uses a PAC membership-inference information budget, not a DP epsilon.
- Possible new contribution: none claimed relative to Wu et al.; this round studies PAC candidate-selection utility.
- Novelty risk: low for the DP baseline itself.
- Further verification: Round 27 already compared local DP-ESA with Select-first PAC.

## 2. Xiao and Devadas, 2023 — PAC Privacy

- Existing method: PAC Privacy calibrates noise from the covariance of a finite set of possible outputs and bounds membership-inference success.
- Difference: Round 29 keeps that accounting and changes the released representation or the noise geometry.
- Possible new contribution: decision-aware covariance weighting and candidate-subspace projection under the same PAC budget.
- Novelty risk: medium. Weighted Gaussian design exists in other privacy literatures; the PAC finite-world candidate-selection instantiation may still be distinct.
- Further verification: confirm the 2023 PAC Privacy paper text if a later independent write-up is prepared. Local copy was not re-fetched in this audit if the network check below failed.

## 3. Zhu, Sridhar, and Devadas, 2026 — Private Prediction via PAC Privacy, arXiv:2601.14033

- Live check: arXiv abstract and HTML were retrieved. Authors: Xiaochen Zhu, Mayuri Sridhar, Srinivas Devadas.
- Existing method: the paper privatizes model predictions with PAC Privacy. It argues that hard one-hot labels are more stable across secret training subsets than softmax confidence vectors, adds Gaussian PAC noise to the one-hot prediction, and releases the argmax. It reports that one-hot privatization retains accuracy at very small per-step MI budgets, while confidence privatization collapses on several classification tasks.
- Difference: Round 29 studies generative in-context candidate selection on SAMSum, not supervised label prediction. One-hot PAC is retained as baseline M2. New methods change the noise geometry of continuous teacher means, project onto the public candidate-difference subspace, or optimize a discrete candidate channel under the same session information budget.
- Possible new contribution: decision-aware PAC calibration and MI-constrained candidate selection with decision fidelity and semantic regret. One-hot encoding itself is not claimed as new.
- Novelty risk: high for any claim that one-hot PAC or output stabilization is new. Lower for the ESA candidate-pool instantiation if independent tests confirm a utility difference.
- Further verification: Zhu et al. also discuss confidence filtering after noisy one-hot release. Round 29 does not implement that distillation filter.

## 4. Joo et al., EMNLP Findings 2025 — Public Data Assisted Differentially Private In-Context Learning

- Existing method: public data assisted DP in-context learning.
- Difference: Round 29 uses a public candidate pool inside a PAC generative ESA protocol, not a new DP-ICL algorithm.
- Novelty risk: low overlap with the certified PAC mechanisms, medium overlap with the public-candidate evaluation setup.
- Further verification: bibliographic details beyond the request were not independently confirmed in this file.

## 5. Calmon and Fawaz, 2012 — Privacy Against Statistical Inference

- Existing method: privacy against statistical inference, including information-theoretic formulations.
- Difference: Round 29 uses mutual information as a PAC accounting device already present in this repository, and optimizes a candidate channel under an MI constraint.
- Novelty risk: high for the claim that MI-constrained release is new. The optimization problem is classical.
- Further verification: the 2012 paper is cited from the request; full text was not re-derived here.

## 6. Zhang and Vorobeychik, USENIX Security 2026 — Residual-PAC Privacy: Automatic Privacy Control Beyond the Gaussian Barrier

- Live check: USENIX Security 2026 page and preprint record were retrieved. Authors: Tao Zhang and Yevgeniy Vorobeychik. arXiv:2506.06530.
- Existing method: Residual-PAC argues that the Auto-PAC Gaussian mutual-information bound is tight only when the unperturbed output is Gaussian and the noise is independent Gaussian. It proposes residual privacy accounting and a Stackelberg noise-selection algorithm.
- Difference: Round 29 keeps the repository's finite-world Gaussian PAC accounting and does not implement Residual-PAC or SR-PAC. New discrete channels are not claimed to inherit the Gaussian MI formula; their mutual information is computed directly from the finite channel.
- Novelty risk: medium. A submission should not describe the Gaussian PAC bound as tight for non-Gaussian one-hot or discrete releases without a separate argument.
- Further verification: if a discrete or one-hot mechanism is later certified only through the Gaussian formula, Residual-PAC's tightness caveat must be addressed.

## 7. Task-aware Gaussian mechanisms

- Existing idea: allocate Gaussian noise according to a task loss rather than isotropic or worst-case sensitivity.
- Difference: Round 29 instantiates this idea with candidate-difference weights `W = sum w_ij d_ij d_ij^T` under a PAC covariance constraint.
- Novelty risk: high for the general idea; lower for the specific finite-world ESA construction.
- Further verification: survey task-aware Gaussian DP papers before claiming priority.

## 8. Geometry-aware differential privacy

- Existing idea: exploit the geometry of the query or output space when calibrating noise.
- Difference: candidate projection uses public candidate geometry, then recalibrates PAC noise on the projected private means.
- Novelty risk: medium to high. Projection before privatization is a standard geometry-aware move.
- Further verification: compare with subspace DP and PCA-DP mechanisms.

## 9. Decision-aware privacy optimization

- Existing idea: optimize a privacy mechanism for a downstream decision rather than reconstruction error.
- Difference: Round 29 measures decision fidelity and semantic regret for generative candidate selection.
- Novelty risk: high at the conceptual level.
- Further verification: search decision-aware privacy and private prediction papers.

## 10. Rate-distortion private prediction

- Existing idea: minimize expected distortion subject to an information or privacy constraint. Blahut-Arimoto is a classical solver.
- Difference: Round 29 applies an MI-constrained channel to public candidate selection for SAMSum ESA. The report does not claim rate-distortion as a new method.
- Novelty risk: high if the contribution is described as inventing the optimization principle; lower if the contribution is the ESA/PAC instantiation and the never-winning compromise analysis.
- Further verification: compare with private prediction papers that already optimize a confusion channel.

## Topic checks requested by the round

| Topic | Status in this audit |
|---|---|
| Weighted noise covariance optimization | Known general idea; PAC-ESA instantiation implemented here |
| Candidate difference subspace projection | Standard linear-algebra fact that ranking depends on differences; privacy recalibration after projection is the experimental question |
| PAC-private candidate selection | Already present in this repository and, per the request, in Zhu et al. (2026) |
| Rate-distortion constrained text selection | Classical optimization; not claimed as new |
| Adaptive information budget allocation | Common in sequential privacy accounting; this round labels full-session allocation as offline |
| Semantic regret in private generation | Used here as a diagnostic; priority not established |

## Live verification log

- Retrieved: Zhu, Sridhar, Devadas, Private Prediction via PAC Privacy, https://arxiv.org/abs/2601.14033
- Retrieved: Zhang and Vorobeychik, Residual-PAC Privacy, USENIX Security 2026, https://www.usenix.org/conference/usenixsecurity26/technical-sessions and arXiv:2506.06530
- Not re-fetched in this pass: Wu et al. ICLR 2024, Xiao and Devadas 2023, Joo et al. 2025, Calmon and Fawaz 2012. Those items remain request-cited and are not independently re-verified here.
- No additional paper was found in this pass that already reports SAMSum ESA decision-aware PAC noise, candidate-difference projection, or MI-constrained never-winning candidate selection. Absence of a search hit is not a priority proof.
