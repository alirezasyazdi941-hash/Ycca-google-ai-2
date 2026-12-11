# Changelog — Yazdi-YCCA-APCA-Lab

**Author:** Alireza Pourhossein Yazdi  
**Repository:** `Yazdi-YCCA-APCA-Lab` (`https://alirezasyazdi941-hash.github.io/YCCA-APCA/`)

## [5.5.0] — Universal Skill Learning, Experience Adaptation & Scientific Benchmark Lab (v5.5)
- **Modular v5.5 Engine (`nlc-core-v55.js`, `nlc-ui-v55.js`, `nlc-worker-v55.js`)**: Added `SkillRouter`, dynamic `SkillHeadModule` registration (`registerSkill` without core rewrite), causal `generateText` with real perplexity calculation, selective freezing scopes (`full`, `fine_tune`, `skill_heads_only`, `shared_core_only`, `specific_skill`) enforced inside `AutogradTape`, and complete IndexedDB checkpoints with resume/compare/import/export.
- **Universal Dataset Manager (`nlc-datasets-v55.js`)**: Multi-format parser (`JSON`/`JSONL`/`CSV`/`TXT`), curated EN/FA/Math/Astronomy/Programming/Document seeds, quarantine of incomplete records, dedup & conflict detection, SHA-256 fingerprint, group-aware split isolation, append without overwrite, sample CRUD, and rollback snapshots.
- **Tools, Verification & Long Context (`nlc-tools-v55.js`, `nlc-longcontext-v55.js`)**: Safe AST arithmetic evaluator (EN/FA), symbolic math/Kepler solver, isolated JS test sandbox + honest static-only Python reporting, `VerificationEngine`, and resumable overlapping chunking with `incomplete` tracking and grounding refusal.
- **Experience Learning, APCA & Study A–H (`nlc-experience-v55.js`, `nlc-apca-v55.js`, `nlc-benchmark-v55.js`)**: Strict anti-leakage separation between Experience Memory and `trainFromExperiences`, 16-feature multi-skill APCA policy controller, optional Qwen collaborator adapter via `./engine.html` / host bridge, 8 automated verification checks, and controlled multi-seed study (Conditions A–H with Student's `t`-test, Wilcoxon signed-rank, Cohen's `d`, 95% CI, and CSV/JSON export).
- **Hybrid Training & Offline Packaging**: Added `train_nlc_hybrid.py` (PyTorch + ONNX), `V55_GUIDE.md`, updated `nlc.html` (`nononick-nlc` headless bridge preserved), and bumped `sw.js` cache to `yazdi-ycca-apca-v55-nlc`.

## [2.2.3] — Logical-reasoning curriculum (v5.4)
- Added `nlc-reason-core-*` (4000/500/300) and `nlc-reason-scale-*` (20000/2000/500) JSON + TXT, `REASONING_DATA.md`, `gen_nlc_reason.py`, `verify_reason.py`.
- Four families (syllogism, conditional, order, disjunction), yes/no/unknown, EN+FA, depth 1-3 train/val and depth 4-5 OOD. Labels verified by an independent model-checking solver (1900 samples, 0 mismatches).

## [2.2.2] — Expanded logic dataset (v5.3)
- Added `nlc-logic-v2-train.json` (400 examples) and `nlc-logic-v2-val.json` (98 examples), bilingual EN/FA, schema v1.0, 9 relation types, 126 train / 32 val negatives (label=false), cross-lingual `pairText` pairs.
- Split is done by fact (no fact appears in both splits); zero exact-text overlap between train/val and with the v5.1 starter files.
- `gen_nlc_logic.py` regenerates the files deterministically: `python3 gen_nlc_logic.py . nlc-logic-train.json nlc-logic-val.json`.

## [2.2.1] — NLC telemetry clarity (v5.2)
- Relabelled losses: "Train Total" (weighted sum of all objectives) vs "Val (LM+Dom)"; the old Train/Val pair was not comparable. Epoch table now shows "Train LM" for a fairer LM-only reference.
- Forgetting monitor now reports sample size (n and correct/total) and says "inconclusive" when n < 30.
- Page bottom padding so the floating "YCCA-APCA Lab" button no longer covers content. Cache bumped to `yazdi-ycca-apca-v3-nlc-xl2`.

## [2.2.0] — XL preset + logic starter datasets (v5.1)
- Added preset `xl` (50,527,584 trainable params, ~771 MB estimated training heap) to model tables, hardware probe, preset buttons and Progressive Scale → XL.
- Added `nlc-logic-train.json` / `nlc-logic-val.json` (bilingual, schema v1.0, leakage-checked against built-in data).

## [2.1.0] — NLC integration (v5)
- Added `nlc.html`: YCCA Neural Language Core with a headless postMessage API (`?headless=1`, namespace `nononick-nlc`) that loads the newest checkpoint from IndexedDB `ycca-neural-db` and returns category, relations, uncertainty and next-token candidates.
- `bridge.js` queries NLC in parallel with each `ask` and attaches `res.nlc` (6 s timeout, never blocks the answer).
- `widget.js` shows the NLC verdict in diagnostics; `index.html` links to NLC; `sw.js` precaches `nlc.html` (cache `yazdi-ycca-apca-v3-nlc`).

## [2.0.0] — Custom Dataset Training, Controlled Research Lab & Flat Offline Release

### Phase 1 — Custom JSON Dataset Training (`ycca-apca-dataset/v2`) & Canonical 16-Feature Registry
- Added `CANONICAL_FEATURE_REGISTRY` (`src/apca/featureRegistry.ts`) defining all 16 bounded strategy features, ranges, and `getFeatureNeutralVector()`.
- Added `src/apca/customDatasetEngine.ts` with schema validation, v1 -> v2 migration, missing-value policy enforcement (`reject` vs `impute_documented`), duplicate/cross-split leakage detection, SHA-256 dataset fingerprinting, CSV/JSON export, and `CustomDatasetStore` IndexedDB persistence.
- Updated `runComparativeExperiment` to train strictly on the `train` split, audit `TrainingDataProvenance`, and fail loudly on custom dataset errors with zero silent fallback.
- Added Dataset Manager UI & class-distribution SVG charts in APCA Tab 1.

### Phase 2 — Experience Memory (`ycca-apca-experience/v1`) & 4-Condition Controlled Study
- Added `ExperienceMemoryLayer` (`src/apca/experienceMemory.ts`) with strict `splitOrigin` guards (`train | live_session` permitted for training/retrieval; `validation | test` blocked).
- Added `ControlledExperimentRunner` (`src/apca/controlledExperiments.ts`) running Conditions A, B, C, and D across 10–30 seeds while tuning Condition D hyperparameters exclusively on `validation` and reporting untouched `test` metrics.

### Phase 3 — Statistical Tests, 7-Mechanism Ablation, Scientific Reports & Flat Offline Pages Build
- Added exact/tie-corrected Wilcoxon signed-rank test, paired Student's t-test (with skewness advisory), rank-biserial `r`, Rosenthal `r`, Holm-Bonferroni correction, 6x6 confusion matrix, per-class P/R/F1, shift robustness, generalization gap, and forgetting rate (`src/apca/statistics.ts`).
- Added 7-mechanism parameter-count-invariant ablation suite (`src/apca/ablation7.ts`) and rendered Δ-accuracy SVG charts + Confusion Matrix Inspector in APCA Tabs 2 & 7.
- Added Markdown, JSON, and print-HTML scientific report exporter (`src/apca/reportGenerator.ts`) crediting Alireza Pourhossein Yazdi.
- Configured flat relative Vite output (`./`), automatic `>24 MB` chunk splitting + `window.fetch` reassembly for GitHub Pages (`<25 MB` per file, 0 subdirectories), offline Service Worker (`./sw.js`), PWA manifest/icons/install prompt, offline connectivity badge, and standalone `./tests.html`.

### Phase 4 — Isolated Capacity Study
- Added `src/apca/capacityStudy.ts` sweeping `hiddenDim = [12, 24, 48]` in isolation (`isIsolatedCapacityStudy: true`, separated in UI and reports from fixed-capacity A–D comparisons).
