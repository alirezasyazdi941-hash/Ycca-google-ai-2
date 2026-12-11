# YCCA / NLC v5.5 — Universal Skill Learning & Scientific Benchmark Lab Guide

**Author:** Alireza Pourhossein Yazdi  
**Version:** `ycca-nlc/5.5`

---

## 1. Architecture Overview (Flat Root, Modular ES Modules)

All v5.5 modules live in the repository root for zero-build GitHub Pages deployment (`< 25 MB` per file, precached in `sw.js`):

| File | Responsibility |
|---|---|
| `nlc.html` | Upgraded v5.5 NLC entry shell + `?headless=1` `nononick-nlc` postMessage bridge (preserved backward-compatible fields + `skill` & `archVersion`). |
| `nlc-core-v55.js` | `BilingualTokenizer` (`bpe-enfa/1.1`), `Tensor`, `AutogradTape` (with `!frozen` skip), `AdamWOptimizer`, `LanguageEncoder`, `ContextNetwork` (Pre-LN Transformer), `SemanticNetwork`, `InternalNeuralMemory`, `RecurrentReasoningNetwork`, `UncertaintyHead`, **`SkillRouter`**, **`SkillHeadModule`** (dynamic multi-skill heads), `NLCModel` (causal LM `generateText`, selective freezing, parameter breakdown), and `NLCTrainer`. |
| `nlc-datasets-v55.js` | `UniversalDatasetManager`: multi-format parser (`JSON`, `JSONL`, `CSV`, `TXT`), bilingual curated seed datasets across 5 core skills, incomplete sample quarantine, deduplication, conflict detection, SHA-256 fingerprinting, group-aware split isolation, append without overwrite, sample CRUD, versioning & rollback. |
| `nlc-tools-v55.js` | `ToolRegistry` + `VerificationEngine`: safe AST arithmetic evaluator (EN/FA digits), symbolic linear/geometry/Kepler/kinematics `solveMathProblem`, static code analyzer (`JS`/`Python`/`HTML`), isolated JS unit-test sandbox (`runJavaScriptSandbox`), JSON parser, and domain-specific verification. |
| `nlc-longcontext-v55.js` | `LongContextProcessor`: exact tokenizer counting, context-limit boundary detection, sentence-aware overlapping chunking, single-pass neural + lexical scoring per chunk, pause/resume/cancel job state, `incomplete` flag, citations, and unsupported-claim refusal. |
| `nlc-experience-v55.js` | `ExperienceLearningSystem`: structured failure/success logging, error taxonomy (`numeric_error`, `unit_mismatch`, `syntax_error`, `hallucination_unsupported`, etc.), strict `splitOrigin` leakage guard (blocks `val`/`test`/`ood` from replay), `validatedForTraining` gating, and `trainFromExperiences`. |
| `nlc-apca-v55.js` | `APCAController`: 16-feature contextual vector, 6 execution strategies (`direct_neural`, `deep_reasoning`, `tool_assisted_verification`, `chunked_retrieval`, `collaborative_qwen`, `abstain_low_confidence`), online feedback weight updates, and independent ablation toggles. |
| `nlc-benchmark-v55.js` | `solveWithPipeline`, `evaluateMultiSkillBenchmark`, `runScientificStudyAH` (Conditions A–H across multiple seeds with Student's `t`-test, Wilcoxon signed-rank, Cohen's `d`, 95% CI, JSON/CSV export), `QwenCollaboratorClient` (`window.__NONONICK_YCCA_HOST__` or `./engine.html` iframe), and 8 automated self-tests (`runAutomatedVerificationTests`). |
| `nlc-worker-v55.js` | ES module Web Worker for hardware probing and off-main-thread `NLCTrainer` execution. |
| `nlc-ui-v55.js` | 6-tab interactive UI (`Architecture & Skills`, `Datasets`, `Skill Training`, `Inference, Tools & Docs`, `Experience`, `Benchmark Lab A–H`), Spatial Topology Canvas, and IndexedDB `"ycca-neural-db"` v5.5 checkpoint store (`Load`, `Resume`, `Compare`, `Export`, `Import`, `Delete`). |
| `train_nlc_hybrid.py` | Optional PyTorch / ONNX desktop or Colab trainer producing weights compatible with browser/large-scale workflows. |

---

## 2. Adding a New Dynamic Skill Without Core Rewrites

You can add new trainable skills at runtime or from imported datasets:

1. **In UI (`Architecture & Skills` tab):** Enter Skill ID (e.g., `quantum_physics`), Label, Domain, comma-separated sub-tasks, and toggle `Supports Tools` -> click **Register Skill**.
2. **In Code:**
   ```js
   model.registerSkill({
     id: 'quantum_physics',
     label: 'Quantum Physics',
     domain: 'physics',
     subLabels: ['wavefunction', 'operators', 'measurement'],
     supportsTools: true,
   });
   ```
   `NLCModel.registerSkill` appends a new `SkillHeadModule`, expands `SkillRouter` rows/biases cleanly without overwriting existing skill weights, and rebinds `NLCTrainer` optimizer state. Datasets importing records with `task_type: "quantum_physics"` also auto-register during training.

---

## 3. Dataset Schemas (`JSON` / `JSONL` / `CSV` / `TXT`)

### Recommended `ycca-nlc-dataset/v5.5` JSON Format
```json
{
  "schemaVersion": "ycca-nlc-dataset/v5.5",
  "name": "Bilingual Math & Astro Pack",
  "examples": [
    {
      "id": "math_ex_1",
      "task_type": "math_reasoning",
      "sub_task": "linear_equation",
      "domain": "math",
      "language": "fa",
      "input": "معادله را حل کن: 3x + 9 = 24",
      "target": "5",
      "group_id": "linear_g1",
      "split": "train",
      "verification": { "method": "numeric_or_rule_based", "expected_result": 5 }
    }
  ]
}
```
- Also supports legacy `nlc-schema/1.0`, `ycca-apca-dataset/v2`, JSON arrays, **JSONL** (1 JSON object per line), **CSV** (`id,input,target,task_type,domain,language,split`), and **TXT** (line/paragraph chunks).
- **Preview Before Commit:** Always inspect valid/quarantined/duplicate/conflict counts and SHA-256 fingerprint before clicking **Commit** or **Append** (preserving existing data and creating a rollback snapshot).

---

## 4. Selective Freezing & Checkpoint Resume

`NLCModel.applyTrainingScope(scopeId, targetSkillId)` supports:
- `full`: Trains shared neural core + all skill heads + router.
- `fine_tune`: Lower LR scales on shared core (`0.25x–0.5x`), full LR on skill heads.
- `skill_heads_only`: Freezes `LanguageEncoder`, `ContextNetwork`, `SemanticNetwork`, `InternalNeuralMemory`, `RecurrentReasoningNetwork`, and `LanguageHead` (`tensor.frozen = true`, skipped by `AutogradTape`).
- `shared_core_only`: Freezes all `SkillHead:*` tensors.
- `specific_skill`: Freezes shared core + every `SkillHead` except `targetSkillId`.

Checkpoints in IndexedDB (`ycca-neural-db`) store weights, `archVersion`, `tokenizerVersion`, vocabulary state, optimizer moments (`m`, `v`, `stepCount`), RNG state, APCA weights, training config, epoch history, and `isComplete: true` so interrupted runs cannot corrupt saved checkpoints and completed checkpoints support exact resume.

---

## 5. Experience Memory vs. Experience-to-Training

- **Experience Memory** stores inference outcomes, error types, confidence, latency, and policy strategy for telemetry and APCA online policy updates.
- **Experience-to-Training (`trainFromExperiences`)** ONLY replays records where:
  1. `splitOrigin` is strictly `'train'` or `'live_session'` (records from `'val'`, `'validation'`, `'test'`, or `'ood'` are **hard-blocked** to prevent evaluation leakage), AND
  2. `validatedForTraining === true` (verified via deterministic tools or explicit validated feedback).

---

## 6. Scientific Benchmark Lab (Conditions A–H)

| Cond | Setup |
|---|---|
| **A** | NLC Untrained Baseline |
| **B** | NLC Trained (APCA Off, Exp Off) |
| **C** | NLC Trained + APCA On |
| **D** | NLC Trained + Experience Learning |
| **E** | NLC Full (Trained + APCA + Exp + Tools) |
| **F** | Qwen Standalone (External Collaborator Baseline — strictly never attributed to NLC weights) |
| **G** | Qwen + NLC Collaboration |
| **H** | Qwen + NLC + APCA |

Exports complete JSON & CSV tables including per-seed accuracies, SD, 95% CI, Cohen's `d`, Student's `t`-test, and Wilcoxon signed-rank `p`-values.

---

## 7. Honest Capability & Browser/Device Boundaries

- **JavaScript Sandbox Only:** Code execution verification runs **JavaScript only** inside an isolated `new Function` test runner. **Python and HTML/CSS are analyzed statically only** (syntax/structure/complexity hints) — the browser does not ship a Python interpreter, and tools explicitly report `executed: false` for Python.
- **Qwen Collaborator Weights:** Qwen2.5 weights are **not hosted inside this GitHub Pages repository** (files are `< 25 MB` each). Conditions **F, G, H** download/load Qwen in browser via WebGPU/WASM (`./engine.html` / `index.html`) when available and report `unavailable` cleanly when weights are not loaded.
- **Browser Heap & Compute Limits:** Training `small` (~44 MB training budget) runs comfortably in browser/worker. `medium` (~230 MB), `large` (~510 MB), and `xl` (~810 MB, 50.5M params) are flagged by `HardwareProbe` and should be trained with `skill_heads_only` in browser or exported to `train_nlc_hybrid.py` on desktop/Colab PyTorch GPU.
- **Statistical Power Advisory:** Multi-seed tests with `n < 15` seeds print a statistical power advisory alongside `p`-values.
