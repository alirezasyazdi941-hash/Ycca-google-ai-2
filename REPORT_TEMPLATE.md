# Scientific Report Template — Yazdi-YCCA-APCA-Lab

- **Author:** Alireza Pourhossein Yazdi (Alireza Yazdi)
- **Project:** Yazdi-YCCA-APCA-Lab (`https://alirezasyazdi941-hash.github.io/YCCA-APCA/`)
- **Report Standards:** Strictly separates **Measured Findings** from **Interpretation & Limitations**, records SHA-256 provenance and hyperparameter snapshots, and refuses to present synthetic results as real-world validation.

---

## 1. Provenance & Experimental Conditions
- **Generated At:** `<ISO-8601>`
- **Dataset:** `<name>` · **Origin:** `<synthetic | hand-labelled | logged>`
- **Dataset SHA-256 Fingerprint:** `<64-hex>`
- **Split Sizes (Train / Validation / Test):** `<n_train> / <n_val> / <n_test>`
- **Anti-Leakage Audit:** `<CLEAN | VIOLATION>` (`splitOrigin` restricted to `train | live_session`)
- **Fixed Capacity Guarantee:** `ycc-baseline` (`102` params), `apca-full-hybrid` (`11,652` params)

## 2. Measured Findings — 4-Condition Controlled Study (A · B · C · D)

| Condition | Params | Test Acc (Mean ± SD) | 95% CI | Macro F1 | ECE | Gen Gap | Tuned α / τ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Condition A: Baseline (`ycc-baseline`) | 102 | | | | | | 0.00 / 0.34 |
| Condition B: APCA (No Exp / No Adapt) | 11,652 | | | | | | 0.00 / 0.34 |
| Condition C: APCA + Experience Memory | 11,652 | | | | | | 0.25 / 0.34 |
| Condition D: APCA + Exp + Val Adaptation | 11,652 | | | | | | |

### Pairwise Seed-Level Statistical Tests (vs Baseline)
- **Wilcoxon Signed-Rank Test:** Exact permutation p-value (`nr <= 14`) or tie-corrected normal approximation (`nr > 14`), `W+`, `W-`, `rank-biserial r`, `Rosenthal r`, small-sample warning (`nr < 15`).
- **Paired Student's t-Test:** `t(df)`, two-sided p-value via regularized incomplete beta function, Cohen's `d`, skewness normality advisory.
- **Multiple Comparisons:** Holm-Bonferroni step-down adjusted p-values (`alpha = 0.05`).

## 3. Measured Findings — 7-Mechanism Feature Ablation (Neutral Vectors)
- Verifies exact **parameter-count invariance** (`paramCountInvariant === true`) while neutralizing each mechanism independently (`experience_memory` and features `[9, 12, 13, 10, 11, 6]`).

## 4. Interpretation & Methodological Boundaries
1. Synthetic datasets verify convergence, pipeline wiring, and anti-leakage invariants — never real-world generalization.
2. Small seed counts (`n < 15`) are explicitly flagged for low statistical power.
3. Any capacity sweep (`hiddenDim = 12, 24, 48`) is strictly isolated in Phase 4 and never mixed into A–D tables.
