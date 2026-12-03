# CO₂ permeability: frozen evaluation protocol v1

Source: tianzhonghua-1021/latent_space_tmp at 41a4f0f0be81e208abc978e8ede9af6dfb2fbdb6 (read only). Target log10(Barrer) at Item grain. Use the previously matched 3a cohort and audit its exclusions and groups. Historical scores are context, not confirmation; the existing cohort has been explored before.

- Primary: randomized balanced five-fold splits with canonical polymer groups intact, seeds 40/42/123/2025/2026; all candidate selection, outcome-guided transformations, and other fitted preprocessing nested inside each training fold. Score pooled held-out predictions within seed; do not score the mean prediction across seeds.
- Baselines: training mean, inner-selected best single modality, and locked historical-style FTIR linear + Chain RBF with regularization tuned inside training only (not assumed to replicate the historical score).
- Candidates: small training-only search over equal normalized kernels, sparse weighted additive fusion, targeted spectral and chain block kernels, and supervised Ridge axes. Compare fresh geometry with changes in held-out predictive error; geometry, coefficients, and gradients are not causal.
- Robustness: broader structure-neighborhood blocks, paired group bootstrap on fixed OOF errors, group-level influence/coverage and target permutation controls. Report full-cohort performance, never claim success based on excluding low-support test samples. Conditional OOF bootstrap is not independent validation; seeds do not create new samples.
- Success A: primary mean seeded nested OOF R² > 0.70, improvement over strong baseline with positive 90% lower paired bound, with sensitivity and applicability-domain findings that support its credibility. Report also the lower bound relative to 0.70 and any out-of-domain collapse.
- Success B: a named, training-fold-only direction or pre-specified direction family gives incremental improvement over a matched comparator; require a positive 90% simultaneous lower paired group-bootstrap bound across confirmatory tests, and credible direction stability across folds and broader blocking. If not met, do not call a result significant.
- Internal evaluation cannot replace external confirmation. Applicability analysis will distinguish structural similarity and spectral support; uncertainty estimates must disclose calibration design and assumptions. Keep all artifacts in destination, omit raw source copies.

Protocol fixed before this implementation's candidate scores were inspected. Amendments and exploratory reruns must be labelled.
