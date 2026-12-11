/**
 * YCCA / NLC v5.5 — UI Application, Checkpoint Store (ycca-neural-db), Dataset UI,
 * Training Workbench, Long-Context/Tools Inference, Experience Center, Benchmark Lab A-H & Spatial View.
 * Author: Alireza Pourhossein Yazdi
 */
'use strict';

import {
  NLC_ARCH_VERSION,
  TOKENIZER_VERSION,
  SeededRNG,
  AdamWOptimizer,
  MODEL_PRESETS,
  DEFAULT_ABLATION,
  DEFAULT_TRAIN_CONFIG,
  TRAINING_SCOPES,
  CORE_SKILL_DEFINITIONS,
  DOMAIN_LABELS,
  NLCModel,
  NLCTrainer,
  hardwareProbe,
} from './nlc-core-v55.js';
import { UniversalDatasetManager } from './nlc-datasets-v55.js';
import { LongContextProcessor } from './nlc-longcontext-v55.js';
import { ToolRegistry, VerificationEngine } from './nlc-tools-v55.js';
import { ExperienceLearningSystem, ERROR_CATEGORIES } from './nlc-experience-v55.js';
import { APCAController, APCA_STRATEGIES, APCA_FEATURE_NAMES } from './nlc-apca-v55.js';
import {
  QwenCollaboratorClient,
  solveWithPipeline,
  evaluateMultiSkillBenchmark,
  SCIENTIFIC_CONDITIONS,
  runScientificStudyAH,
  exportStudyToCSV,
  runAutomatedVerificationTests,
} from './nlc-benchmark-v55.js';

const DB_NAME = 'ycca-neural-db';
const DB_STORE = 'checkpoints';

function esc(s) {
  return String(s ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}

function fmtNum(v, d = 3) {
  const n = Number(v);
  return Number.isFinite(n) ? n.toFixed(d) : '—';
}

function fmtPct(v) {
  const n = Number(v);
  return Number.isFinite(n) ? `${(n * 100).toFixed(1)}%` : '—';
}

function serializeCheckpointToJSON(record) {
  const clone = structuredCloneSafe(record);
  if (clone.modelState?.tensors) {
    clone.modelState.tensors = clone.modelState.tensors.map((t) => ({
      ...t,
      data: Array.from(t.data),
    }));
  }
  if (clone.modelState?.episodic) {
    clone.modelState.episodic = clone.modelState.episodic.map((e) => ({
      ...e,
      embedding: Array.from(e.embedding ?? []),
    }));
  }
  if (clone.optimizerState) {
    clone.optimizerState = {
      ...clone.optimizerState,
      m: (clone.optimizerState.m ?? []).map((a) => Array.from(a)),
      v: (clone.optimizerState.v ?? []).map((a) => Array.from(a)),
    };
  }
  return JSON.stringify(clone, null, 2);
}

function hydrateCheckpointFromJSON(raw) {
  const rec = typeof raw === 'string' ? JSON.parse(raw) : structuredCloneSafe(raw);
  if (!rec || !rec.modelState) throw new Error('Invalid checkpoint JSON: missing modelState.');
  if (Array.isArray(rec.modelState.tensors)) {
    rec.modelState.tensors = rec.modelState.tensors.map((t) => ({
      ...t,
      data: new Float32Array(Array.isArray(t.data) ? t.data : Object.values(t.data ?? {})),
    }));
  }
  if (Array.isArray(rec.modelState.episodic)) {
    rec.modelState.episodic = rec.modelState.episodic.map((e) => ({
      ...e,
      embedding: new Float32Array(Array.isArray(e.embedding) ? e.embedding : Object.values(e.embedding ?? {})),
    }));
  }
  if (rec.optimizerState) {
    rec.optimizerState = {
      ...rec.optimizerState,
      m: (rec.optimizerState.m ?? []).map((a) => new Float32Array(Array.isArray(a) ? a : Object.values(a ?? {}))),
      v: (rec.optimizerState.v ?? []).map((a) => new Float32Array(Array.isArray(a) ? a : Object.values(a ?? {}))),
    };
  }
  return rec;
}

function structuredCloneSafe(obj) {
  try {
    return typeof structuredClone === 'function' ? structuredClone(obj) : JSON.parse(JSON.stringify(obj));
  } catch {
    return JSON.parse(JSON.stringify(obj));
  }
}

function downloadFile(filename, content, mime = 'application/json') {
  const blob = new Blob([content], { type: mime });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

// ---- Checkpoint Store (IndexedDB "ycca-neural-db", preserves headless compatibility) ----
export class CheckpointStoreV55 {
  constructor() {
    this.db = null;
  }

  async openDB() {
    if (typeof indexedDB === 'undefined') return null;
    if (this.db) return this.db;
    return new Promise((resolve, reject) => {
      try {
        const req = indexedDB.open(DB_NAME, 1);
        req.onupgradeneeded = () => {
          const db = req.result;
          if (!db.objectStoreNames.contains(DB_STORE)) {
            db.createObjectStore(DB_STORE, { keyPath: 'metadata.id' });
          }
        };
        req.onsuccess = () => {
          this.db = req.result;
          resolve(this.db);
        };
        req.onerror = () => reject(req.error);
      } catch (e) {
        resolve(null);
      }
    });
  }

  async list() {
    const db = await this.openDB();
    if (!db) return [];
    return new Promise((resolve) => {
      try {
        const req = db.transaction(DB_STORE, 'readonly').objectStore(DB_STORE).getAll();
        req.onsuccess = () => {
          const rows = (req.result ?? []).filter((r) => r && r.metadata);
          rows.sort((a, b) => (b.metadata.createdAt ?? 0) - (a.metadata.createdAt ?? 0));
          resolve(rows);
        };
        req.onerror = () => resolve([]);
      } catch {
        resolve([]);
      }
    });
  }

  async save(record) {
    const db = await this.openDB();
    if (!db) throw new Error('IndexedDB unavailable in this context.');
    return new Promise((resolve, reject) => {
      try {
        const tx = db.transaction(DB_STORE, 'readwrite');
        tx.objectStore(DB_STORE).put(record);
        tx.oncomplete = () => resolve(record.metadata);
        tx.onerror = () => reject(tx.error);
      } catch (e) {
        reject(e);
      }
    });
  }

  async load(id) {
    const db = await this.openDB();
    if (!db) return null;
    return new Promise((resolve) => {
      try {
        const req = db.transaction(DB_STORE, 'readonly').objectStore(DB_STORE).get(id);
        req.onsuccess = () => resolve(req.result ?? null);
        req.onerror = () => resolve(null);
      } catch {
        resolve(null);
      }
    });
  }

  async remove(id) {
    const db = await this.openDB();
    if (!db) return;
    return new Promise((resolve) => {
      try {
        const tx = db.transaction(DB_STORE, 'readwrite');
        tx.objectStore(DB_STORE).delete(id);
        tx.oncomplete = () => resolve(true);
        tx.onerror = () => resolve(false);
      } catch {
        resolve(false);
      }
    });
  }
}

// ---- Main NLC v5.5 Lab Application Controller ----
export class NLCLabApp {
  constructor(root) {
    this.root = root;
    this.activeTab = 'architecture';
    this.spatialOpen = false;
    this.spatialRaf = null;

    // Core subsystems
    this.model = new NLCModel('small', { ...DEFAULT_ABLATION }, 202604);
    this.trainer = new NLCTrainer(this.model);
    this.datasetManager = new UniversalDatasetManager();
    this.experienceSystem = new ExperienceLearningSystem();
    this.apca = new APCAController({ enabled: true, useExperience: true, useVerificationPolicy: true });
    this.tools = new ToolRegistry(this.model);
    this.verifier = new VerificationEngine(this.tools);
    this.longContextProc = new LongContextProcessor(this.model.tokenizer, this.model);
    this.checkpointStore = new CheckpointStoreV55();
    this.qwenClient = new QwenCollaboratorClient();

    // Training & UI State
    this.trainConfig = { ...DEFAULT_TRAIN_CONFIG };
    this.selectedTrainDatasetId = 'all_merged';
    this.selectedTrainSkillFilter = 'all';
    this.isTraining = false;
    this.worker = null;
    this.workerCancelRequested = false;
    this.liveProgress = { step: 0, totalSteps: 0, loss: 0, msg: 'Idle' };
    this.lastTrainOutcome = null;
    this.hardwareReport = null;

    // Dataset Preview State
    this.rawImportText = '';
    this.importPreview = null;
    this.inspectDatasetId = 'seed_math_reasoning';

    // Inference / Long-Context State
    this.lastPipelineResult = null;
    this.lastGenerationResult = null;
    this.activeLongContextJob = null;
    this.longContextCancelled = false;
    this.inferenceAPCAEnabled = true;
    this.forcedSkillId = 'auto';

    // Experience State
    this.expFilter = { status: 'all', taskType: 'all', errorType: 'all', onlyValidated: false };
    this.editingExpId = null;
    this.lastExpTrainOutcome = null;

    // Benchmark & Study State
    this.checkpoints = [];
    this.compareSelection = [];
    this.compareReport = null;
    this.lastBenchmarkComparison = null;
    this.lastStudyAH = null;
    this.studyRunning = false;
    this.studyProgressText = '';
    this.qwenStatus = { available: false, reason: 'Not probed yet' };
    this.autoTestResults = null;
    this.noticeBanner = null;

    this.initWorker();
    void this.bootstrapAsync();
  }

  initWorker() {
    if (typeof Worker === 'undefined') return;
    try {
      this.worker = new Worker('./nlc-worker-v55.js', { type: 'module' });
      this.worker.onerror = () => {
        this.worker = null;
      };
    } catch {
      this.worker = null;
    }
  }

  async bootstrapAsync() {
    await Promise.all([
      this.datasetManager.loadFromStorage(),
      this.experienceSystem.loadFromStorage(),
      this.refreshCheckpoints(),
      this.runHardwareProbe(),
    ]);
    this.render();
  }

  async runHardwareProbe() {
    try {
      this.hardwareReport = await hardwareProbe.probeHardware();
    } catch {
      this.hardwareReport = null;
    }
  }

  async refreshCheckpoints() {
    this.checkpoints = await this.checkpointStore.list();
  }

  setNotice(text, kind = 'info') {
    this.noticeBanner = text ? { text, kind } : null;
  }

  // ---- Model & Skill Operations ----
  switchPreset(preset) {
    if (this.isTraining) return;
    this.model = new NLCModel(preset, { ...this.model.ablation }, 202604);
    this.trainer = new NLCTrainer(this.model);
    this.tools = new ToolRegistry(this.model);
    this.verifier = new VerificationEngine(this.tools);
    this.longContextProc = new LongContextProcessor(this.model.tokenizer, this.model);
    this.setNotice(`Initialized fresh ${preset.toUpperCase()} model (${this.model.getParameterBreakdown().totalTrainableParams.toLocaleString()} params).`, 'ok');
    this.render();
  }

  scalePreset(nextPreset) {
    if (this.isTraining) return;
    this.model = this.model.scaleToPreset(nextPreset);
    this.trainer = new NLCTrainer(this.model);
    this.tools = new ToolRegistry(this.model);
    this.verifier = new VerificationEngine(this.tools);
    this.longContextProc = new LongContextProcessor(this.model.tokenizer, this.model);
    this.setNotice(`Progressively scaled current weights & custom skills to ${nextPreset.toUpperCase()}.`, 'ok');
    this.render();
  }

  registerCustomSkill({ id, label, domain, subLabelsRaw, supportsTools }) {
    const cleanId = String(id ?? '').trim().toLowerCase().replace(/[^a-z0-9_]/g, '_');
    if (!cleanId) {
      this.setNotice('Skill ID must contain alphanumeric characters.', 'warn');
      this.render();
      return;
    }
    const subLabels = String(subLabelsRaw ?? 'core,reasoning,verification')
      .split(',')
      .map((s) => s.trim())
      .filter(Boolean);
    this.model.registerSkill({
      id: cleanId,
      label: String(label || cleanId).trim(),
      domain: DOMAIN_LABELS.includes(domain) ? domain : 'general_concept',
      subLabels: subLabels.length > 0 ? subLabels : ['core', 'reasoning', 'verification'],
      supportsTools: Boolean(supportsTools),
      description: `User-registered dynamic skill (${cleanId})`,
    });
    this.trainer.rebindOptimizer();
    this.setNotice(`Registered dynamic SkillHead:${cleanId} & expanded SkillRouter without rewriting core.`, 'ok');
    this.render();
  }

  // ---- Training Pipeline (Worker + Graceful Async Fallback) ----
  async startTraining() {
    if (this.isTraining) return;
    const splits = this.datasetManager.getSplits(this.selectedTrainDatasetId, this.selectedTrainSkillFilter);
    if (splits.train.length === 0) {
      this.setNotice('Selected dataset/filter has 0 training samples.', 'warn');
      this.render();
      return;
    }
    if (!splits.leakageCheckPassed) {
      this.setNotice(`Blocked ${splits.overlapCount} overlapping train samples that matched val/test to prevent leakage.`, 'warn');
    }

    this.isTraining = true;
    this.workerCancelRequested = false;
    this.liveProgress = {
      step: 0,
      totalSteps: this.trainConfig.epochs * Math.max(1, Math.ceil(splits.train.length / this.trainConfig.batchSize)),
      loss: 0,
      msg: 'Training started…',
    };
    this.render();

    const cfg = { ...this.trainConfig };
    const runId = `tr_${Date.now()}`;

    if (this.worker) {
      try {
        await new Promise((resolve, reject) => {
          const onMsg = (ev) => {
            const m = ev.data;
            if (!m || m.id !== runId) return;
            if (m.type === 'step') {
              this.liveProgress = {
                step: m.step,
                totalSteps: m.totalSteps,
                loss: m.loss,
                msg: `Step ${m.step}/${m.totalSteps} · Loss ${m.loss.toFixed(4)}`,
              };
              this.updateProgressDom();
            } else if (m.type === 'epoch') {
              this.trainer.history.push(m.point);
              this.liveProgress.msg = `Epoch ${m.point.epoch} · Train ${m.point.trainLoss.toFixed(4)} · Val ${m.point.valLoss.toFixed(4)}`;
              this.render();
            } else if (m.type === 'trainDone') {
              this.worker.removeEventListener('message', onMsg);
              this.model = NLCModel.deserializeState(m.modelState);
              this.trainer = new NLCTrainer(this.model);
              this.trainer.optimizer.importMoments(m.optimizerState);
              this.trainer.history = m.history ?? this.trainer.history;
              this.tools = new ToolRegistry(this.model);
              this.verifier = new VerificationEngine(this.tools);
              this.longContextProc = new LongContextProcessor(this.model.tokenizer, this.model);
              this.lastTrainOutcome = {
                ...m,
                datasetId: this.selectedTrainDatasetId,
                skillFilter: this.selectedTrainSkillFilter,
                trainingScope: cfg.trainingScope,
              };
              resolve();
            } else if (m.type === 'error') {
              this.worker.removeEventListener('message', onMsg);
              reject(new Error(m.message));
            }
          };
          this.worker.addEventListener('message', onMsg);
          this.worker.postMessage({
            type: 'train',
            id: runId,
            modelState: this.model.serializeState(),
            optimizerState: this.trainer.optimizer.exportMoments(),
            history: this.trainer.history,
            trainExamples: splits.train,
            valExamples: splits.val,
            config: cfg,
          });
        });
      } catch (err) {
        this.setNotice(`Worker training fallback (${err.message}). Running on main thread…`, 'warn');
        await this.runMainThreadTraining(splits.train, splits.val, cfg);
      }
    } else {
      await this.runMainThreadTraining(splits.train, splits.val, cfg);
    }

    this.isTraining = false;
    const statusLabel = this.lastTrainOutcome?.cancelled
      ? 'Training cancelled cleanly (checkpoint marked incomplete if saved now).'
      : this.lastTrainOutcome?.earlyStopped
        ? 'Training stopped via early stopping.'
        : `Training complete (${this.lastTrainOutcome?.durationMs?.toFixed(0) ?? 0} ms).`;
    this.setNotice(statusLabel, this.lastTrainOutcome?.overfittingDetected ? 'warn' : 'ok');
    this.render();
  }

  async runMainThreadTraining(trainExamples, valExamples, cfg) {
    await new Promise((r) => setTimeout(r, 10));
    const res = this.trainer.train(trainExamples, valExamples, cfg, {
      shouldCancel: () => this.workerCancelRequested,
      onStepComplete: (step, totalSteps, loss) => {
        this.liveProgress = { step, totalSteps, loss, msg: `Step ${step}/${totalSteps} · Loss ${loss.toFixed(4)}` };
      },
    });
    this.lastTrainOutcome = {
      ...res,
      datasetId: this.selectedTrainDatasetId,
      skillFilter: this.selectedTrainSkillFilter,
      trainingScope: cfg.trainingScope,
    };
  }

  cancelTraining() {
    this.workerCancelRequested = true;
    this.worker?.postMessage({ type: 'cancel' });
  }

  updateProgressDom() {
    const el = this.root.querySelector('#nlc-live-progress-text');
    if (el) el.textContent = this.liveProgress.msg;
  }

  // ---- Checkpoints ----
  async saveCheckpoint(customName, notes = '') {
    const b = this.model.getParameterBreakdown();
    const lastHist = this.trainer.history[this.trainer.history.length - 1] ?? null;
    const dsMeta = this.datasetManager.listDatasets().find((d) => d.id === this.selectedTrainDatasetId);
    const modelState = this.model.serializeState();
    const optimizerState = this.trainer.optimizer.exportMoments();
    const byteSize = JSON.stringify({
      vocab: modelState.tokenizer.vocab.length,
      tensorCount: modelState.tensors.length,
    }).length + modelState.tensors.reduce((a, t) => a + t.data.byteLength, 0);

    const isComplete = this.trainer.history.length > 0 && !this.lastTrainOutcome?.cancelled;

    const record = {
      metadata: {
        id: `ckpt_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 6)}`,
        name: (customName || '').trim() || `NLC-${this.model.config.preset.toUpperCase()} Ep${this.trainer.history.length}`,
        preset: this.model.config.preset,
        archVersion: NLC_ARCH_VERSION,
        tokenizerVersion: this.model.tokenizer.version ?? TOKENIZER_VERSION,
        trainableParams: b.totalTrainableParams,
        activeParams: b.activeTrainableParams,
        epochsTrained: this.trainer.history.length,
        stepsTrained: this.trainer.optimizer.stepCount,
        lastTrainLoss: lastHist ? lastHist.trainLoss : null,
        lastValLoss: lastHist ? lastHist.valLoss : null,
        lastSkillAcc: lastHist ? lastHist.valSkillAccuracy : null,
        datasetId: this.selectedTrainDatasetId,
        datasetFingerprint: dsMeta?.fingerprint ?? 'merged-catalog',
        trainingScope: this.trainConfig.trainingScope,
        skills: this.model.listSkills().map((s) => s.id),
        isComplete,
        byteSize,
        notes: String(notes ?? ''),
        createdAt: Date.now(),
      },
      modelState,
      optimizerState,
      schedulerState: {
        stepCount: this.trainer.optimizer.stepCount,
        epochsCompleted: this.trainer.history.length,
        peakLR: this.trainConfig.learningRate,
        minLR: this.trainConfig.minLearningRate,
        warmupSteps: this.trainConfig.warmupSteps,
      },
      rngState: this.trainer.rng.getState(),
      apcaConfig: this.apca.serialize(),
      trainConfig: { ...this.trainConfig },
      history: [...this.trainer.history],
    };

    await this.checkpointStore.save(record);
    await this.refreshCheckpoints();
    this.setNotice(`Saved checkpoint "${record.metadata.name}" (${isComplete ? 'complete' : 'incomplete'}).`, 'ok');
    this.render();
  }

  async loadCheckpoint(id, andResume = false) {
    const rec = await this.checkpointStore.load(id);
    if (!rec) return;
    this.model = NLCModel.deserializeState(rec.modelState);
    this.trainer = new NLCTrainer(this.model);
    if (rec.optimizerState) this.trainer.optimizer.importMoments(rec.optimizerState);
    if (rec.rngState !== undefined) this.trainer.rng.setState(rec.rngState);
    if (Array.isArray(rec.history)) this.trainer.history = [...rec.history];
    if (rec.apcaConfig) this.apca = APCAController.deserialize(rec.apcaConfig);
    if (rec.trainConfig) this.trainConfig = { ...DEFAULT_TRAIN_CONFIG, ...rec.trainConfig };
    this.tools = new ToolRegistry(this.model);
    this.verifier = new VerificationEngine(this.tools);
    this.longContextProc = new LongContextProcessor(this.model.tokenizer, this.model);
    this.setNotice(`Loaded checkpoint "${rec.metadata.name}" (${rec.metadata.archVersion ?? 'v1.0'}, steps=${rec.metadata.stepsTrained ?? 0}).`, 'ok');
    this.render();
    if (andResume) {
      await this.startTraining();
    }
  }

  async exportCheckpoint(id) {
    const rec = await this.checkpointStore.load(id);
    if (!rec) return;
    const json = serializeCheckpointToJSON(rec);
    downloadFile(`${rec.metadata.name.replace(/[^a-z0-9_-]/gi, '_')}.nlc-ckpt.json`, json);
  }

  async importCheckpointFile(rawText) {
    try {
      const rec = hydrateCheckpointFromJSON(rawText);
      if (!rec.metadata) {
        rec.metadata = {
          id: `ckpt_imp_${Date.now().toString(36)}`,
          name: `Imported (${rec.modelState?.config?.preset ?? 'custom'})`,
          preset: rec.modelState?.config?.preset ?? 'small',
          archVersion: rec.modelState?.archVersion ?? NLC_ARCH_VERSION,
          tokenizerVersion: rec.modelState?.tokenizer?.version ?? TOKENIZER_VERSION,
          trainableParams: (rec.modelState?.tensors ?? []).reduce((a, t) => a + t.data.length, 0),
          epochsTrained: rec.history?.length ?? 0,
          stepsTrained: rec.optimizerState?.stepCount ?? 0,
          lastTrainLoss: null,
          lastValLoss: null,
          datasetFingerprint: 'external_hybrid_import',
          trainingScope: 'external',
          isComplete: true,
          createdAt: Date.now(),
        };
      } else {
        rec.metadata.id = `ckpt_imp_${Date.now().toString(36)}`;
        rec.metadata.createdAt = Date.now();
      }
      await this.checkpointStore.save(rec);
      await this.refreshCheckpoints();
      await this.loadCheckpoint(rec.metadata.id, false);
    } catch (err) {
      this.setNotice(`Checkpoint import failed: ${err.message}`, 'warn');
      this.render();
    }
  }

  async compareSelectedCheckpoints() {
    if (this.compareSelection.length !== 2) {
      this.setNotice('Select exactly 2 checkpoints to compare.', 'warn');
      this.render();
      return;
    }
    const [a, b] = await Promise.all([
      this.checkpointStore.load(this.compareSelection[0]),
      this.checkpointStore.load(this.compareSelection[1]),
    ]);
    if (!a || !b) return;
    this.compareReport = { a: a.metadata, b: b.metadata };
    this.render();
  }

  // ---- Inference, Tools & Long-Context Workbench ----
  async runInferencePipeline(prompt, docContext = '') {
    const cleanPrompt = String(prompt ?? '').trim();
    if (!cleanPrompt) return;

    this.apca.enabled = this.inferenceAPCAEnabled;
    const contextLimit = this.model.config.maxSeqLen;
    const lcAnalysis = docContext ? this.longContextProc.analyzeLength(docContext, contextLimit) : null;

    if (docContext && lcAnalysis?.exceedsContext) {
      // Create resumable hierarchical long-context job
      this.activeLongContextJob = this.longContextProc.createJob(docContext, cleanPrompt, {
        chunkTokens: Math.max(24, Math.min(64, contextLimit - 16)),
        overlapTokens: 12,
      });
      this.longContextCancelled = false;
    } else {
      this.activeLongContextJob = null;
    }

    const forcedMeta = this.forcedSkillId !== 'auto'
      ? { input: cleanPrompt, context: docContext, task_type: this.forcedSkillId }
      : null;

    const solved = await solveWithPipeline({
      model: this.model,
      input: cleanPrompt,
      context: docContext,
      apcaController: this.apca,
      toolRegistry: this.tools,
      verifier: this.verifier,
      experienceSystem: this.experienceSystem,
      exampleMeta: forcedMeta,
      recordExperience: true,
      splitOrigin: 'live_session',
      checkpointId: this.checkpoints[0]?.metadata?.id ?? null,
    });

    this.lastPipelineResult = solved;
    this.lastGenerationResult = this.model.generateText(cleanPrompt, { maxNewTokens: 14, temperature: 0.45, topK: 6 });
    this.render();
  }

  async stepOrResumeLongContext(maxChunks = Infinity) {
    if (!this.activeLongContextJob) return;
    this.longContextCancelled = false;
    const res = await this.longContextProc.processJob(this.activeLongContextJob, {
      maxChunksPerCall: maxChunks,
      shouldCancel: () => this.longContextCancelled,
    });
    if (this.lastPipelineResult) {
      this.lastPipelineResult.longContextResult = res;
      this.lastPipelineResult.finalResponseText = res.answer;
    }
    this.render();
  }

  async submitInferenceFeedback(reward) {
    const res = this.lastPipelineResult;
    if (!res) return;
    this.apca.updateFromFeedback({
      featuresVector: res.policy.features.vector,
      chosenStrategy: res.policy.strategy,
      reward,
    });
    if (res.recordedExp) {
      await this.experienceSystem.updateExperience(res.recordedExp.id, {
        success: reward > 0,
        errorType: reward > 0 ? 'none' : (res.verification.errorType === 'none' ? 'prediction_mismatch' : res.verification.errorType),
        validatedForTraining: reward > 0 ? true : res.recordedExp.validatedForTraining,
      });
    }
    this.setNotice(
      reward > 0
        ? `Recorded positive feedback (+1) -> APCA policy weights updated (count=${this.apca.feedbackCount}).`
        : `Recorded negative feedback (-1) -> APCA penalized ${res.policy.strategy} and flagged experience.`,
      'ok'
    );
    this.render();
  }

  // ---- Benchmark & Studies ----
  async runApcaComparisonBenchmark() {
    const dsId = this.selectedTrainDatasetId;
    const [withApca, withoutApca] = await Promise.all([
      evaluateMultiSkillBenchmark({
        model: this.model,
        datasetManager: this.datasetManager,
        datasetId: dsId,
        apcaEnabled: true,
        experienceSystem: this.experienceSystem,
        useTools: true,
      }),
      evaluateMultiSkillBenchmark({
        model: this.model,
        datasetManager: this.datasetManager,
        datasetId: dsId,
        apcaEnabled: false,
        experienceSystem: null,
        useTools: false,
      }),
    ]);
    this.lastBenchmarkComparison = { datasetId: dsId, withApca, withoutApca };
    this.render();
  }

  async runControlledStudy(seedsText, epochs, conditionIds) {
    if (this.studyRunning) return;
    this.studyRunning = true;
    this.studyProgressText = 'Initializing study…';
    this.render();
    try {
      const seeds = String(seedsText || '11,22,33')
        .split(',')
        .map((s) => Number(s.trim()))
        .filter((n) => Number.isFinite(n));
      this.lastStudyAH = await runScientificStudyAH({
        datasetManager: this.datasetManager,
        datasetId: this.selectedTrainDatasetId,
        preset: 'small',
        seeds: seeds.length > 0 ? seeds : [11, 22, 33],
        epochs: Math.max(1, Number(epochs) || 4),
        experienceSystem: this.experienceSystem,
        qwenClient: this.qwenClient,
        conditionIds,
        onProgress: (idx, total, label) => {
          this.studyProgressText = `Running ${idx}/${total}: ${label}`;
          const el = this.root.querySelector('#nlc-study-progress');
          if (el) el.textContent = this.studyProgressText;
        },
      });
      this.setNotice('Controlled scientific study completed.', 'ok');
    } catch (err) {
      this.setNotice(`Study failed: ${err.message}`, 'warn');
    } finally {
      this.studyRunning = false;
      this.studyProgressText = '';
      this.render();
    }
  }

  // ---- SVG Charts ----
  renderLossChartSVG(history) {
    if (!history || history.length === 0) {
      return `<div class="notice">No training epochs recorded yet. Run training to plot Train vs Validation Loss.</div>`;
    }
    const w = 680, h = 210, pad = 34;
    const losses = history.flatMap((p) => [p.trainLoss, p.valLoss, p.lmLoss].filter(Number.isFinite));
    const maxL = Math.max(1, ...losses);
    const minL = Math.min(0, ...losses);
    const span = Math.max(1e-4, maxL - minL);
    const xAt = (i) => pad + (history.length === 1 ? (w - pad * 2) / 2 : (i / (history.length - 1)) * (w - pad * 2));
    const yAt = (v) => h - pad - ((v - minL) / span) * (h - pad * 2);

    const pathFor = (key) =>
      history.map((p, i) => `${i === 0 ? 'M' : 'L'}${xAt(i).toFixed(1)},${yAt(p[key]).toFixed(1)}`).join(' ');

    return `
      <div class="chart-wrap">
        <svg class="chart-svg" viewBox="0 0 ${w} ${h}">
          <line x1="${pad}" y1="${pad}" x2="${pad}" y2="${h - pad}" stroke="#334155" stroke-width="1"/>
          <line x1="${pad}" y1="${h - pad}" x2="${w - pad}" y2="${h - pad}" stroke="#334155" stroke-width="1"/>
          <path d="${pathFor('trainLoss')}" fill="none" stroke="#06b6d4" stroke-width="2.2"/>
          <path d="${pathFor('valLoss')}" fill="none" stroke="#f59e0b" stroke-width="2.2"/>
          <path d="${pathFor('lmLoss')}" fill="none" stroke="#10b981" stroke-width="1.6" stroke-dasharray="4 3"/>
          <text x="${pad + 6}" y="${pad + 12}" fill="#06b6d4" font-size="11">Train Total (${history[history.length - 1].trainLoss.toFixed(3)})</text>
          <text x="${pad + 155}" y="${pad + 12}" fill="#f59e0b" font-size="11">Val Loss (${history[history.length - 1].valLoss.toFixed(3)})</text>
          <text x="${pad + 295}" y="${pad + 12}" fill="#10b981" font-size="11">Train LM (${history[history.length - 1].lmLoss.toFixed(3)})</text>
        </svg>
      </div>`;
  }

  renderStudyChartSVG(study) {
    const done = (study?.conditions ?? []).filter((c) => c.status === 'completed');
    if (done.length === 0) return '';
    const w = 680, h = 210, pad = 36;
    const bw = Math.min(64, (w - pad * 2) / done.length - 12);
    const bars = done.map((c, idx) => {
      const x = pad + 14 + idx * ((w - pad * 2) / done.length);
      const val = c.accStats?.mean ?? 0;
      const barH = val * (h - pad * 2);
      const y = h - pad - barH;
      const fill = c.conditionId === 'E' || c.conditionId === 'H' ? '#10b981' : c.conditionId === 'A' ? '#64748b' : '#06b6d4';
      return `
        <rect x="${x.toFixed(1)}" y="${y.toFixed(1)}" width="${bw.toFixed(1)}" height="${barH.toFixed(1)}" rx="3" fill="${fill}" opacity="0.88"/>
        <text x="${(x + bw / 2).toFixed(1)}" y="${(y - 6).toFixed(1)}" fill="#e2e8f0" font-size="11" text-anchor="middle">${(val * 100).toFixed(1)}%</text>
        <text x="${(x + bw / 2).toFixed(1)}" y="${h - 14}" fill="#94a3b8" font-size="11" text-anchor="middle">${esc(c.conditionId)}</text>`;
    }).join('');
    return `
      <div class="chart-wrap">
        <svg class="chart-svg" viewBox="0 0 ${w} ${h}">
          <line x1="${pad}" y1="${h - pad}" x2="${w - pad}" y2="${h - pad}" stroke="#334155" stroke-width="1"/>
          ${bars}
        </svg>
      </div>`;
  }

  // ---- Main Render ----
  render() {
    const b = this.model.getParameterBreakdown();
    const skills = this.model.listSkills();
    const expPatterns = this.experienceSystem.analyzePatterns();

    const tabs = [
      { id: 'architecture', label: 'Architecture & Skills' },
      { id: 'datasets', label: `Datasets (${this.datasetManager.listDatasets().length})` },
      { id: 'training', label: 'Skill Training' },
      { id: 'inference', label: 'Inference, Tools & Docs' },
      { id: 'experience', label: `Experience (${expPatterns.totalRecords})` },
      { id: 'benchmark', label: 'Benchmark Lab A–H' },
    ];

    this.root.innerHTML = `
      <header class="lab-header">
        <div class="lab-brand">YCCA / NLC v5.5 <span style="color:var(--accent-cyan);font-size:.75rem;margin-left:6px">Universal Skill Core</span></div>
        <nav class="lab-nav" role="tablist">
          ${tabs.map((t) => `<button class="lab-nav-btn ${this.activeTab === t.id ? 'active' : ''}" data-tab="${t.id}">${esc(t.label)}</button>`).join('')}
        </nav>
        <button class="lab-header-cta" id="btn-toggle-spatial">${this.spatialOpen ? 'Close Topology' : 'Spatial Topology'}</button>
      </header>

      <section class="telemetry-strip">
        <div class="telemetry-cell"><div class="telemetry-label">Arch &amp; Preset</div><div class="telemetry-value">${esc(b.archVersion)} · ${esc(b.preset.toUpperCase())}</div></div>
        <div class="telemetry-cell"><div class="telemetry-label">Trainable / Unfrozen</div><div class="telemetry-value">${b.totalTrainableParams.toLocaleString()} / ${b.unfrozenTrainableParams.toLocaleString()}</div></div>
        <div class="telemetry-cell"><div class="telemetry-label">Skills &amp; Heads</div><div class="telemetry-value">${skills.length} Active Heads</div></div>
        <div class="telemetry-cell"><div class="telemetry-label">Vocab / Ctx Limit</div><div class="telemetry-value">${this.model.tokenizer.vocabSize}/${this.model.config.vocabCapacity} · ${this.model.config.maxSeqLen}t</div></div>
        <div class="telemetry-cell"><div class="telemetry-label">Epochs / Steps</div><div class="telemetry-value">${this.trainer.history.length} ep · ${this.trainer.optimizer.stepCount} st</div></div>
        <div class="telemetry-cell"><div class="telemetry-label">Compute / APCA</div><div class="telemetry-value">${esc(this.hardwareReport?.activeComputeBackend ?? 'cpu-typedarray')} · ${this.apca.enabled ? 'APCA ON' : 'APCA OFF'}</div></div>
      </section>

      <main class="lab-body">
        <div class="lab-container">
          ${this.noticeBanner ? `<div class="notice ${this.noticeBanner.kind === 'warn' ? 'notice-warn' : this.noticeBanner.kind === 'ok' ? 'notice-ok' : ''}">${esc(this.noticeBanner.text)}</div>` : ''}
          ${this.renderActiveTab(b, skills, expPatterns)}
        </div>
      </main>

      <div class="spatial-overlay" id="nlc-spatial-overlay" ${this.spatialOpen ? '' : 'hidden'}>
        <div class="spatial-bar">
          <strong>YCCA / NLC v5.5 Spatial Architecture Topology (${skills.length} Trainable Skill Heads)</strong>
          <button class="btn" id="btn-close-spatial">Return to Lab</button>
        </div>
        <canvas class="spatial-canvas" id="nlc-spatial-canvas"></canvas>
        <div class="spatial-summary">Shared Core (${b.dModel ?? this.model.config.dModel}d) -> SkillRouter (${skills.length} skills) -> SkillHeads + Tool Verification + APCA Policy Loop</div>
      </div>
    `;

    this.bindEvents();
    if (this.spatialOpen) this.startSpatialAnimation();
    else this.stopSpatialAnimation();
  }

  renderActiveTab(b, skills, expPatterns) {
    if (this.activeTab === 'architecture') return this.renderArchitectureTab(b, skills);
    if (this.activeTab === 'datasets') return this.renderDatasetsTab();
    if (this.activeTab === 'training') return this.renderTrainingTab();
    if (this.activeTab === 'inference') return this.renderInferenceTab(skills);
    if (this.activeTab === 'experience') return this.renderExperienceTab(expPatterns, skills);
    return this.renderBenchmarkTab();
  }

  renderArchitectureTab(b, skills) {
    const hw = this.hardwareReport;
    const presets = Object.keys(MODEL_PRESETS);
    return `
      <div class="split-grid">
        <div style="display:flex;flex-direction:column;gap:16px">
          <div class="panel">
            <div class="panel-header"><h2 class="panel-title">Model Scale &amp; Presets</h2><span class="panel-subtitle">Real TypedArray + Autograd</span></div>
            <div class="grid-4" style="margin-bottom:12px">
              ${presets.map((p) => `<button class="btn ${this.model.config.preset === p ? 'btn-primary' : ''}" data-preset="${p}">${p.toUpperCase()}</button>`).join('')}
            </div>
            <div class="control-group">
              <div class="control-label"><span>Progressive Scale (Preserves Weights &amp; Custom Skills)</span></div>
              <div class="grid-4">
                ${presets.map((p) => `<button class="btn" data-scale-preset="${p}">→ ${p.toUpperCase()}</button>`).join('')}
              </div>
            </div>
            <div class="notice">
              Weight RAM: <strong>${b.estimatedWeightMemoryMB.toFixed(2)} MB</strong> ·
              Training AdamW RAM: <strong>${b.estimatedTrainingMemoryMB.toFixed(2)} MB</strong> ·
              Tied Params: <strong>${b.tiedParams.toLocaleString()}</strong>
            </div>
          </div>

          <div class="panel">
            <div class="panel-header"><h2 class="panel-title">Hardware Feasibility Probe</h2><button class="btn" id="btn-reprobe">Re-probe</button></div>
            ${hw ? `
              <div class="notice">
                <div>WebGPU: <strong class="${hw.webGpuAvailable ? 'status-ok' : 'status-warn'}">${esc(hw.webGpuAdapterInfo)}</strong></div>
                <div>WASM SIMD: <strong>${hw.wasmSimdSupported ? 'Yes' : 'No'}</strong> · Cores: <strong>${hw.hardwareConcurrency}</strong> · Memory: <strong>${hw.deviceMemoryGB ?? '?'} GB</strong></div>
                <div style="margin-top:6px">
                  ${presets.map((p) => `<div>${p.toUpperCase()}: <span class="${hw.feasibility[p].canTrain ? 'status-ok' : 'status-warn'}">${hw.feasibility[p].canTrain ? 'Trainable' : 'Allocate/Inference Only'}</span> (~${hw.feasibility[p].requiredMemoryMB} MB)</div>`).join('')}
                </div>
              </div>
            ` : `<div class="notice">Probing browser compute capabilities…</div>`}
          </div>

          <div class="panel">
            <div class="panel-header"><h2 class="panel-title">Architectural Ablation Switches</h2></div>
            ${[
              ['useContext', 'Shared Context Transformer'],
              ['useSemantic', 'Semantic Role/Relation/Domain Network'],
              ['useMemory', 'Internal Episodic & Parametric Memory'],
              ['useReasoning', 'Recurrent Iterative Reasoning Loop'],
              ['useSkillHeads', 'SkillRouter + Task-Specific SkillHeads'],
            ].map(([k, label]) => `
              <label class="toggle-row">
                <span>${esc(label)}</span>
                <input type="checkbox" data-ablation="${k}" ${this.model.ablation[k] !== false ? 'checked' : ''} />
              </label>
            `).join('')}
          </div>
        </div>

        <div style="display:flex;flex-direction:column;gap:16px">
          <div class="panel">
            <div class="panel-header"><h2 class="panel-title">Dynamic Skill Registration (Zero Core Rewrite)</h2><span class="panel-subtitle">Expands SkillRouter + allocates SkillHeadModule</span></div>
            <div class="two-col-grid">
              <div class="control-group"><label class="control-label">Skill ID (snake_case)</label><input class="input-field" id="inp-skill-id" placeholder="e.g. physics_mechanics" /></div>
              <div class="control-group"><label class="control-label">Display Label</label><input class="input-field" id="inp-skill-label" placeholder="e.g. Classical Mechanics" /></div>
              <div class="control-group"><label class="control-label">Domain</label>
                <select class="select-field" id="inp-skill-domain">
                  ${DOMAIN_LABELS.map((d) => `<option value="${esc(d)}">${esc(d)}</option>`).join('')}
                </select>
              </div>
              <div class="control-group"><label class="control-label">Sub-Tasks (comma separated)</label><input class="input-field" id="inp-skill-subs" value="concept,derivation,verification" /></div>
            </div>
            <div class="btn-row" style="align-items:center">
              <label style="display:flex;align-items:center;gap:6px;font-size:.82rem"><input type="checkbox" id="inp-skill-tools" checked /> Supports External Tools / Verifier</label>
              <button class="btn btn-primary" id="btn-register-skill">Register Skill &amp; Expand Router</button>
            </div>
          </div>

          <div class="panel">
            <div class="panel-header"><h2 class="panel-title">Real Parameter Audit (${b.modules.length} Modules)</h2><span class="panel-subtitle">Total ${b.totalTrainableParams.toLocaleString()}</span></div>
            <table class="data-table">
              <thead><tr><th>Module</th><th class="num">Trainable</th><th class="num">Width</th><th class="num">Memory</th><th>Role</th></tr></thead>
              <tbody>
                ${b.modules.map((m) => `
                  <tr>
                    <td class="mono">${esc(m.module)}</td>
                    <td class="num">${m.trainableParams.toLocaleString()}</td>
                    <td class="num">${m.neuronWidth}</td>
                    <td class="num">${(m.memoryBytes / 1024).toFixed(1)} KB</td>
                    <td>${esc(m.description)}</td>
                  </tr>
                `).join('')}
              </tbody>
            </table>
          </div>

          <div class="panel">
            <div class="panel-header"><h2 class="panel-title">Hybrid PyTorch / Browser Workflow</h2><span class="panel-subtitle">train_nlc_hybrid.py</span></div>
            <div class="notice">
              Browser training uses real Float32 autograd/AdamW inside Web Workers for small/medium runs and rapid experimentation.
              For heavy multi-domain runs (Medium / Large / XL), run <code>python3 train_nlc_hybrid.py --preset medium --dataset ... --export-nlc-json ckpt.json --export-onnx model.onnx</code> on desktop/Colab and import the resulting JSON checkpoint in the Training tab.
            </div>
          </div>
        </div>
      </div>
    `;
  }

  renderDatasetsTab() {
    const datasets = this.datasetManager.listDatasets();
    const curDs = this.datasetManager.datasets.get(this.inspectDatasetId) ?? this.datasetManager.datasets.values().next().value;
    const prev = this.importPreview;
    return `
      <div class="split-grid">
        <div style="display:flex;flex-direction:column;gap:16px">
          <div class="panel">
            <div class="panel-header"><h2 class="panel-title">Import Dataset / Document</h2><span class="panel-subtitle">JSON, JSONL, CSV, TXT</span></div>
            <div class="control-group">
              <label class="control-label">Upload File (.json, .jsonl, .csv, .txt)</label>
              <input type="file" class="input-field" id="inp-ds-file" accept=".json,.jsonl,.csv,.txt,.md" />
            </div>
            <div class="control-group">
              <label class="control-label">Or Load Existing Project Dataset</label>
              <div class="btn-row">
                <button class="btn" data-fetch-ds="./nlc-logic-train.json">nlc-logic-train.json</button>
                <button class="btn" data-fetch-ds="./nlc-logic-v2-train.json">nlc-logic-v2-train.json</button>
                <button class="btn" data-fetch-ds="./strategy-selection-dataset.v2.json">strategy-v2.json</button>
              </div>
            </div>
            <div class="control-group">
              <label class="control-label">Dataset Name</label>
              <input class="input-field" id="inp-ds-name" value="${esc(prev?.datasetName ?? 'Custom Multi-Skill Dataset')}" />
            </div>
            <div class="control-group">
              <label class="control-label">Target Mode (Append preserves history &amp; enables rollback)</label>
              <select class="select-field" id="inp-ds-target">
                <option value="__new__">+ Create New Dataset (No Overwrite)</option>
                ${datasets.filter((d) => !d.isBaselineSeed).map((d) => `<option value="${esc(d.id)}">Append to: ${esc(d.name)} (v${d.version})</option>`).join('')}
              </select>
            </div>
            <div class="two-col-grid">
              <div class="control-group">
                <label class="control-label">Default Skill</label>
                <select class="select-field" id="inp-ds-skill">
                  <option value="">Auto-detect</option>
                  ${this.model.listSkills().map((s) => `<option value="${esc(s.id)}">${esc(s.label)}</option>`).join('')}
                </select>
              </div>
              <div class="control-group">
                <label class="control-label">Default Domain</label>
                <select class="select-field" id="inp-ds-domain">
                  <option value="">Auto-detect</option>
                  ${DOMAIN_LABELS.map((d) => `<option value="${esc(d)}">${esc(d)}</option>`).join('')}
                </select>
              </div>
            </div>
            <div class="control-group">
              <label class="control-label">Raw Input (JSON / JSONL / CSV / Plain Text)</label>
              <textarea class="textarea-field" id="inp-ds-raw" placeholder='Paste JSON/JSONL/CSV/Text here... e.g. {"input":"2x+6=14","target":"4","task_type":"math_reasoning"}'>${esc(this.rawImportText)}</textarea>
            </div>
            <div class="btn-row">
              <button class="btn" id="btn-preview-ds">Preview &amp; Validate</button>
              <button class="btn btn-primary" id="btn-save-ds" ${prev?.validExamples?.length ? '' : 'disabled'}>Save / Append Dataset</button>
            </div>
          </div>
        </div>

        <div style="display:flex;flex-direction:column;gap:16px">
          ${prev ? `
            <div class="panel">
              <div class="panel-header"><h2 class="panel-title">Import Preview &amp; Quality Audit</h2><span class="panel-subtitle">${esc(prev.detectedFormat)} · ${esc(prev.detectedSchema)}</span></div>
              <div class="grid-4" style="margin-bottom:10px">
                <div class="notice">Valid: <strong class="status-ok">${prev.validExamples.length}</strong></div>
                <div class="notice">Rejected: <strong class="${prev.rejectedExamples.length ? 'status-warn' : ''}">${prev.rejectedExamples.length}</strong></div>
                <div class="notice">Deduped: <strong>${prev.duplicatesRemoved}</strong></div>
                <div class="notice">Real Tokens: <strong>${prev.totalTokens}</strong></div>
              </div>
              <div class="notice">Split Preview (Group-aware anti-leakage): Train=${prev.splitPreview.train} · Val=${prev.splitPreview.val} · Test=${prev.splitPreview.test} · Conflicts=${prev.conflicts.length}</div>
            </div>
          ` : ''}

          <div class="panel">
            <div class="panel-header"><h2 class="panel-title">Dataset Catalog (${datasets.length})</h2></div>
            <table class="data-table">
              <thead><tr><th>Name</th><th>Skill / Domain</th><th class="num">Ver</th><th class="num">Tr / Va / Te</th><th>SHA-256</th><th>Actions</th></tr></thead>
              <tbody>
                ${datasets.map((d) => `
                  <tr>
                    <td><strong>${esc(d.name)}</strong> ${d.isBaselineSeed ? '<span class="status-ok" style="font-size:.7rem">[Seed]</span>' : ''}</td>
                    <td class="mono">${esc(d.task_type)}<br/><span style="color:var(--text-muted)">${esc(d.domain)}</span></td>
                    <td class="num">v${d.version}</td>
                    <td class="num">${d.train} / ${d.val} / ${d.test}</td>
                    <td class="mono">${esc(String(d.fingerprint).slice(0, 10))}…</td>
                    <td>
                      <div class="btn-row">
                        <button class="btn" data-inspect-ds="${esc(d.id)}">Inspect</button>
                        <button class="btn" data-export-ds="${esc(d.id)}">JSON</button>
                        ${d.historyCount > 0 ? `<button class="btn" data-rollback-ds="${esc(d.id)}">Rollback</button>` : ''}
                        ${!d.isBaselineSeed ? `<button class="btn btn-danger" data-delete-ds="${esc(d.id)}">Del</button>` : ''}
                      </div>
                    </td>
                  </tr>
                `).join('')}
              </tbody>
            </table>
          </div>

          ${curDs ? `
            <div class="panel">
              <div class="panel-header"><h2 class="panel-title">Sample CRUD: ${esc(curDs.name)} (v${curDs.version})</h2><span class="panel-subtitle">${curDs.examples.length} items</span></div>
              <div class="two-col-grid" style="margin-bottom:10px">
                <input class="input-field" id="inp-crud-input" placeholder="Sample input / question..." />
                <input class="input-field" id="inp-crud-target" placeholder="Target / expected answer..." />
              </div>
              <div class="btn-row" style="margin-bottom:12px">
                <select class="select-field" id="inp-crud-split" style="width:auto">
                  <option value="train">train</option><option value="val">val</option><option value="test">test</option>
                </select>
                <button class="btn btn-primary" id="btn-crud-add" data-ds-id="${esc(curDs.id)}">+ Add Sample (New Version)</button>
              </div>
              <table class="data-table">
                <thead><tr><th>Split</th><th>Skill</th><th>Input</th><th>Target</th><th>Tokens</th><th></th></tr></thead>
                <tbody>
                  ${curDs.examples.slice(0, 20).map((ex) => `
                    <tr>
                      <td class="mono">${esc(ex.split)}</td>
                      <td class="mono">${esc(ex.task_type)}</td>
                      <td style="max-width:260px;white-space:normal">${esc(String(ex.input).slice(0, 90))}</td>
                      <td style="max-width:180px;white-space:normal">${esc(String(ex.target ?? '').slice(0, 60))}</td>
                      <td class="num">${ex.tokenCount ?? '—'}</td>
                      <td><button class="btn btn-danger" data-del-sample="${esc(ex.id)}" data-ds-id="${esc(curDs.id)}">✕</button></td>
                    </tr>
                  `).join('')}
                </tbody>
              </table>
            </div>
          ` : ''}
        </div>
      </div>
    `;
  }

  renderTrainingTab() {
    const datasets = this.datasetManager.listDatasets();
    const skills = this.model.listSkills();
    const splits = this.datasetManager.getSplits(this.selectedTrainDatasetId, this.selectedTrainSkillFilter);
    const out = this.lastTrainOutcome;

    return `
      <div class="split-grid">
        <div style="display:flex;flex-direction:column;gap:16px">
          <div class="panel">
            <div class="panel-header"><h2 class="panel-title">Training Configuration</h2><span class="panel-subtitle">Real Autograd + AdamW</span></div>
            <div class="control-group">
              <label class="control-label">Training Dataset</label>
              <select class="select-field" id="sel-tr-ds">
                <option value="all_merged" ${this.selectedTrainDatasetId === 'all_merged' ? 'selected' : ''}>All Datasets Merged</option>
                <option value="custom_only" ${this.selectedTrainDatasetId === 'custom_only' ? 'selected' : ''}>Custom Imported Only</option>
                ${datasets.map((d) => `<option value="${esc(d.id)}" ${this.selectedTrainDatasetId === d.id ? 'selected' : ''}>${esc(d.name)} (${d.train}/${d.val}/${d.test})</option>`).join('')}
              </select>
            </div>
            <div class="control-group">
              <label class="control-label">Skill / Domain Filter</label>
              <select class="select-field" id="sel-tr-skill-filter">
                <option value="all" ${this.selectedTrainSkillFilter === 'all' ? 'selected' : ''}>All Skills (Multi-Skill Joint)</option>
                ${skills.map((s) => `<option value="${esc(s.id)}" ${this.selectedTrainSkillFilter === s.id ? 'selected' : ''}>${esc(s.label)}</option>`).join('')}
              </select>
            </div>
            <div class="control-group">
              <label class="control-label">Selective Freezing / Training Scope</label>
              <select class="select-field" id="sel-tr-scope">
                ${Object.values(TRAINING_SCOPES).map((sc) => `<option value="${sc.id}" ${this.trainConfig.trainingScope === sc.id ? 'selected' : ''}>${esc(sc.label)}</option>`).join('')}
              </select>
            </div>
            ${this.trainConfig.trainingScope === 'specific_skill' ? `
              <div class="control-group">
                <label class="control-label">Target Unfrozen Skill Head</label>
                <select class="select-field" id="sel-tr-target-skill">
                  ${skills.map((s) => `<option value="${esc(s.id)}" ${this.trainConfig.targetSkillId === s.id ? 'selected' : ''}>${esc(s.label)}</option>`).join('')}
                </select>
              </div>
            ` : ''}
            <div class="two-col-grid">
              <div class="control-group"><label class="control-label">Epochs</label><input type="number" class="input-field" id="inp-tr-epochs" value="${this.trainConfig.epochs}" min="1" max="100" /></div>
              <div class="control-group"><label class="control-label">Batch Size</label><input type="number" class="input-field" id="inp-tr-batch" value="${this.trainConfig.batchSize}" min="1" max="64" /></div>
              <div class="control-group"><label class="control-label">Peak LR</label><input type="number" step="0.0005" class="input-field" id="inp-tr-lr" value="${this.trainConfig.learningRate}" /></div>
              <div class="control-group"><label class="control-label">Early Stop Patience</label><input type="number" class="input-field" id="inp-tr-patience" value="${this.trainConfig.earlyStoppingPatience}" min="0" max="20" /></div>
              <div class="control-group"><label class="control-label">Skill Loss Weight</label><input type="number" step="0.1" class="input-field" id="inp-tr-skw" value="${this.trainConfig.skillWeight}" /></div>
              <div class="control-group"><label class="control-label">EWC Anchor Weight</label><input type="number" step="0.01" class="input-field" id="inp-tr-ewc" value="${this.trainConfig.ewcWeight}" /></div>
            </div>
            <div class="notice" style="margin-bottom:10px">
              Active Split: <strong>Train=${splits.train.length}</strong> · <strong>Val=${splits.val.length}</strong> · <strong>Test=${splits.test.length}</strong> · Leakage Check: <strong class="${splits.leakageCheckPassed ? 'status-ok' : 'status-err'}">${splits.leakageCheckPassed ? 'PASS' : 'OVERLAP BLOCKED'}</strong>
            </div>
            <div class="btn-row">
              <button class="btn btn-primary" id="btn-start-train" ${this.isTraining ? 'disabled' : ''}>${this.trainer.history.length > 0 ? 'Continue Training' : 'Start Training'}</button>
              <button class="btn btn-danger" id="btn-cancel-train" ${this.isTraining ? '' : 'disabled'}>Stop / Cancel</button>
            </div>
            <div class="mono" id="nlc-live-progress-text" style="margin-top:8px;font-size:.78rem;color:var(--accent-cyan)">${esc(this.liveProgress.msg)}</div>
          </div>

          <div class="panel">
            <div class="panel-header"><h2 class="panel-title">Save / Import Checkpoint</h2></div>
            <div class="control-group"><label class="control-label">Checkpoint Name</label><input class="input-field" id="inp-ckpt-name" placeholder="e.g. NLC-Small Multi-Skill Ep8" /></div>
            <div class="control-group"><label class="control-label">Notes</label><input class="input-field" id="inp-ckpt-notes" placeholder="Dataset, scope, observations..." /></div>
            <div class="btn-row" style="margin-bottom:10px">
              <button class="btn btn-primary" id="btn-save-ckpt">Save Full v5.5 Checkpoint</button>
            </div>
            <div class="control-group">
              <label class="control-label">Import JSON / Hybrid Checkpoint</label>
              <input type="file" class="input-field" id="inp-import-ckpt" accept=".json" />
            </div>
          </div>
        </div>

        <div style="display:flex;flex-direction:column;gap:16px">
          <div class="panel">
            <div class="panel-header"><h2 class="panel-title">Training &amp; Validation Telemetry</h2><span class="panel-subtitle">${this.trainer.history.length} epochs</span></div>
            ${this.renderLossChartSVG(this.trainer.history)}
            ${out ? `
              <div class="notice ${out.overfittingDetected || out.forgetting?.forgettingDetected ? 'notice-warn' : 'notice-ok'}" style="margin-top:10px">
                Scope: <strong>${esc(out.trainingScope)}</strong> · Duration: <strong>${out.durationMs?.toFixed(0)} ms</strong> ·
                Skill Acc: <strong>${fmtPct(out.forgetting?.skillAccuracyBefore)} → ${fmtPct(out.forgetting?.skillAccuracyAfter)}</strong> ·
                Overfitting: <strong>${out.overfittingDetected ? 'Warning (val gap > 0.35)' : 'No'}</strong> ·
                Forgetting: <strong>${out.forgetting?.forgettingDetected ? 'Detected' : 'Stable'}</strong>
              </div>
            ` : ''}
            ${this.trainer.history.length > 0 ? `
              <table class="data-table" style="margin-top:10px">
                <thead><tr><th>Ep</th><th>Step</th><th class="num">Train Total</th><th class="num">Train LM</th><th class="num">Val Loss</th><th class="num">Val Skill</th><th class="num">Val Dom</th><th class="num">LR</th></tr></thead>
                <tbody>
                  ${this.trainer.history.slice(-12).reverse().map((p) => `
                    <tr>
                      <td class="mono">${p.epoch}</td>
                      <td class="mono">${p.step}</td>
                      <td class="num">${fmtNum(p.trainLoss, 4)}</td>
                      <td class="num">${fmtNum(p.lmLoss, 4)}</td>
                      <td class="num">${fmtNum(p.valLoss, 4)}</td>
                      <td class="num">${fmtPct(p.valSkillAccuracy)}</td>
                      <td class="num">${fmtPct(p.valDomainAccuracy)}</td>
                      <td class="num">${Number(p.learningRate).toExponential(1)}</td>
                    </tr>
                  `).join('')}
                </tbody>
              </table>
            ` : ''}
          </div>

          <div class="panel">
            <div class="panel-header">
              <h2 class="panel-title">Saved Checkpoints (${this.checkpoints.length})</h2>
              <button class="btn" id="btn-compare-ckpts">Compare Selected (2)</button>
            </div>
            ${this.checkpoints.length === 0 ? `<div class="notice">No checkpoints saved in IndexedDB yet.</div>` : `
              <table class="data-table">
                <thead><tr><th>Cmp</th><th>Name</th><th>Preset / Arch</th><th class="num">Ep / St</th><th class="num">Val Loss</th><th>Status</th><th>Actions</th></tr></thead>
                <tbody>
                  ${this.checkpoints.map((c) => {
                    const m = c.metadata;
                    return `
                      <tr>
                        <td><input type="checkbox" data-cmp-ckpt="${esc(m.id)}" ${this.compareSelection.includes(m.id) ? 'checked' : ''} /></td>
                        <td><strong>${esc(m.name)}</strong><br/><span class="mono" style="font-size:.7rem;color:var(--text-muted)">${esc(String(m.datasetFingerprint ?? '').slice(0, 12))}</span></td>
                        <td class="mono">${esc(m.preset)} · ${esc(m.archVersion ?? 'v1.0')}</td>
                        <td class="num">${m.epochsTrained ?? 0} / ${m.stepsTrained ?? 0}</td>
                        <td class="num">${m.lastValLoss !== null && m.lastValLoss !== undefined ? fmtNum(m.lastValLoss, 4) : '—'}</td>
                        <td>${m.isComplete === false ? '<span class="status-warn">Incomplete</span>' : '<span class="status-ok">Complete</span>'}</td>
                        <td>
                          <div class="btn-row">
                            <button class="btn" data-load-ckpt="${esc(m.id)}">Load</button>
                            <button class="btn btn-primary" data-resume-ckpt="${esc(m.id)}">Resume</button>
                            <button class="btn" data-export-ckpt="${esc(m.id)}">Export</button>
                            <button class="btn btn-danger" data-del-ckpt="${esc(m.id)}">Del</button>
                          </div>
                        </td>
                      </tr>
                    `;
                  }).join('')}
                </tbody>
              </table>
            `}
            ${this.compareReport ? `
              <div class="notice" style="margin-top:10px">
                <strong>Comparison:</strong>
                ${esc(this.compareReport.a.name)} (Ep ${this.compareReport.a.epochsTrained}, Val ${fmtNum(this.compareReport.a.lastValLoss, 4)})
                vs
                ${esc(this.compareReport.b.name)} (Ep ${this.compareReport.b.epochsTrained}, Val ${fmtNum(this.compareReport.b.lastValLoss, 4)})
              </div>
            ` : ''}
          </div>
        </div>
      </div>
    `;
  }

  renderInferenceTab(skills) {
    const res = this.lastPipelineResult;
    const gen = this.lastGenerationResult;
    const job = this.activeLongContextJob;
    const trainedSteps = this.trainer.optimizer.stepCount;

    return `
      <div class="split-grid">
        <div style="display:flex;flex-direction:column;gap:16px">
          <div class="panel">
            <div class="panel-header"><h2 class="panel-title">Query, Tools &amp; Long Context</h2></div>
            <div class="control-group">
              <label class="control-label">Prompt / Problem (EN / FA / Math / Astronomy / Code)</label>
              <textarea class="textarea-field" id="inp-inf-prompt" style="min-height:80px" placeholder="e.g. معادله خطی را حل کن: 3x + 9 = 24  OR  Mars orbits at 1.524 AU; Kepler period?">معادله خطی را حل کن: 3x + 9 = 24</textarea>
            </div>
            <div class="control-group">
              <label class="control-label">Optional Document / Context (Long-Context Window Check)</label>
              <textarea class="textarea-field" id="inp-inf-context" style="min-height:90px" placeholder="Paste long article, code snippet, or scientific document here..."></textarea>
            </div>
            <div class="two-col-grid">
              <div class="control-group">
                <label class="control-label">Skill Routing</label>
                <select class="select-field" id="sel-inf-skill">
                  <option value="auto" ${this.forcedSkillId === 'auto' ? 'selected' : ''}>Auto (SkillRouter)</option>
                  ${skills.map((s) => `<option value="${esc(s.id)}" ${this.forcedSkillId === s.id ? 'selected' : ''}>Force: ${esc(s.label)}</option>`).join('')}
                </select>
              </div>
              <div class="control-group">
                <label class="control-label">APCA Policy Controller</label>
                <label class="toggle-row" style="border:none;padding:6px 0">
                  <span>Enable APCA Strategy</span>
                  <input type="checkbox" id="chk-inf-apca" ${this.inferenceAPCAEnabled ? 'checked' : ''} />
                </label>
              </div>
            </div>
            <div class="btn-row">
              <button class="btn btn-primary" id="btn-run-pipeline">Solve &amp; Verify (Pipeline)</button>
              <button class="btn" id="btn-expand-vocab">Expand Vocab from Corpus</button>
            </div>
          </div>

          ${job ? `
            <div class="panel">
              <div class="panel-header"><h2 class="panel-title">Long-Context Job (${job.processedCount}/${job.chunks.length} chunks)</h2></div>
              <div class="notice ${job.incomplete ? 'notice-warn' : 'notice-ok'}">
                Tokens: <strong>${job.analysis.tokenCount}</strong> (Context Limit: ${job.analysis.contextLimit}) ·
                Status: <strong>${job.incomplete ? 'INCOMPLETE' : 'COMPLETE'}</strong>
              </div>
              <div class="btn-row" style="margin-top:8px">
                <button class="btn" id="btn-lc-step">Process 1 Chunk</button>
                <button class="btn btn-primary" id="btn-lc-resume">Resume All Remaining</button>
                <button class="btn btn-danger" id="btn-lc-pause">Pause / Cancel</button>
              </div>
            </div>
          ` : ''}
        </div>

        <div style="display:flex;flex-direction:column;gap:16px">
          ${res ? `
            <div class="panel">
              <div class="panel-header">
                <h2 class="panel-title">Pipeline Output &amp; Verification</h2>
                <span class="${res.verification.verified ? 'status-ok' : 'status-warn'}">${res.verification.verified ? 'VERIFIED' : esc(res.verification.errorType)}</span>
              </div>
              ${trainedSteps === 0 ? `<div class="notice notice-warn" style="margin-bottom:10px">Note: Neural model has 0 training steps (untrained weights); deterministic tools/verifiers still operate honestly, while neural routing &amp; LM generation reflect initial weights until trained.</div>` : ''}
              <div class="notice" style="margin-bottom:10px">
                <div style="font-size:.75rem;color:var(--text-muted)">FINAL RESPONSE</div>
                <div style="font-size:1rem;font-weight:600;margin-top:4px;white-space:pre-wrap">${esc(res.finalResponseText)}</div>
                <div style="margin-top:6px;font-size:.78rem;color:var(--text-secondary)">
                  APCA Strategy: <strong>${esc(res.policy.strategyLabel)}</strong> ·
                  Verification (${esc(res.verification.method)}): <strong>${esc(res.verification.details)}</strong> ·
                  Latency: <strong>${res.latencyMs.toFixed(1)} ms</strong>
                </div>
              </div>

              <div class="btn-row" style="margin-bottom:12px">
                <button class="btn btn-primary" id="btn-fb-pos">Feedback: Helpful ✓ (Update APCA + Verify Exp)</button>
                <button class="btn btn-danger" id="btn-fb-neg">Feedback: Wrong ✕ (Penalize Policy)</button>
              </div>

              ${gen ? `
                <div class="notice" style="margin-bottom:12px">
                  <strong>Pure Neural Causal LM Continuation (Model Weights Only):</strong>
                  <div class="mono" style="margin-top:4px">"${esc(gen.generatedText || '(EOS)')}" · Tokens: ${gen.tokenCount} · Perplexity: ${Number.isFinite(gen.perplexity) ? gen.perplexity.toFixed(2) : '∞'}</div>
                </div>
              ` : ''}

              ${res.toolInvocation ? `
                <div class="notice" style="margin-bottom:12px">
                  <strong>Tool Executed:</strong> <span class="mono">${esc(res.toolInvocation.toolName)}</span> (executed=${res.toolInvocation.executed})
                  <pre class="mono" style="margin:6px 0 0;white-space:pre-wrap;font-size:.74rem">${esc(JSON.stringify(res.toolInvocation.output, null, 2))}</pre>
                </div>
              ` : ''}

              <div class="two-col-grid">
                <div>
                  <div style="font-size:.78rem;font-weight:600;margin-bottom:6px">Skill Router Distribution</div>
                  ${res.neuralOut.skillDistribution.map((s) => `
                    <div style="margin-bottom:6px">
                      <div class="control-label"><span>${esc(s.label)}</span><span class="mono">${fmtPct(s.probability)}</span></div>
                      <div class="bar-track"><div class="bar-fill" style="width:${(s.probability * 100).toFixed(1)}%"></div></div>
                    </div>
                  `).join('')}
                </div>
                <div>
                  <div style="font-size:.78rem;font-weight:600;margin-bottom:6px">Uncertainty &amp; Reasoning Trace</div>
                  <div class="notice">
                    Confidence: <strong>${fmtPct(res.neuralOut.uncertainty.confidence)}</strong> ·
                    Entropy: <strong>${fmtNum(res.neuralOut.uncertainty.normalizedEntropy, 3)}</strong> ·
                    Steps: <strong>${res.neuralOut.stepsExecuted}</strong>
                    <div style="margin-top:4px">${esc(res.neuralOut.uncertainty.reason)}</div>
                  </div>
                </div>
              </div>
            </div>
          ` : `<div class="panel"><div class="notice">Enter a prompt or document on the left and click <strong>Solve &amp; Verify</strong>.</div></div>`}
        </div>
      </div>
    `;
  }

  renderExperienceTab(expPatterns, skills) {
    const filtered = this.experienceSystem.queryExperiences(this.expFilter);
    const replayPreview = this.experienceSystem.buildReplayTrainingSet();
    const o = this.lastExpTrainOutcome;

    return `
      <div class="split-grid">
        <div style="display:flex;flex-direction:column;gap:16px">
          <div class="panel">
            <div class="panel-header"><h2 class="panel-title">Experience-to-Training Pipeline</h2><span class="panel-subtitle">Replay + Consolidation</span></div>
            <div class="notice" style="margin-bottom:10px">
              <strong>Strict Architecture Separation:</strong> Experience Memory stores runtime records; only <em>deterministically verified</em> or <em>human-approved</em> records from <code>train</code>/<code>live_session</code> enter gradient updates. Self-confirmed outputs are never promoted automatically.
            </div>
            <div class="notice" style="margin-bottom:10px">
              Replay Buffer Ready: <strong>${replayPreview.examples.length}</strong> samples
              (Hard Errors: ${replayPreview.hardCount}, Old Review: ${replayPreview.reviewCount},
              <span class="status-ok">Blocked Eval/Test Origins: ${replayPreview.blockedEvalCount}</span>)
            </div>
            <div class="btn-row">
              <button class="btn btn-primary" id="btn-train-from-exp" ${replayPreview.examples.length === 0 ? 'disabled' : ''}>Train Model from Verified Experiences</button>
              <button class="btn" id="btn-export-exp">Export Experience JSON</button>
            </div>
            ${o ? `
              <div class="notice ${o.ran ? 'notice-ok' : 'notice-warn'}" style="margin-top:10px">
                ${o.ran
                  ? `Experience-to-Training updated weights on ${o.replay.examples.length} verified records. Val Loss Δ=${o.valLossDelta.toFixed(4)} (${o.beforeVal.valLoss.toFixed(3)} → ${o.afterVal.valLoss.toFixed(3)}) · Skill Acc Δ=${(o.skillAccDelta * 100).toFixed(1)}%`
                  : esc(o.reason)}
              </div>
            ` : ''}
          </div>

          <div class="panel">
            <div class="panel-header"><h2 class="panel-title">Recurring Error Patterns (${expPatterns.recurringErrors.length})</h2></div>
            ${expPatterns.recurringErrors.length === 0 ? `<div class="notice">No recurring errors detected yet.</div>` : `
              <table class="data-table">
                <thead><tr><th>Skill</th><th>Error Type</th><th class="num">Count</th></tr></thead>
                <tbody>
                  ${expPatterns.recurringErrors.slice(0, 8).map((e) => `
                    <tr><td class="mono">${esc(e.taskType)}</td><td class="status-warn">${esc(e.errorType)}</td><td class="num">${e.count}</td></tr>
                  `).join('')}
                </tbody>
              </table>
            `}
          </div>
        </div>

        <div class="panel">
          <div class="panel-header"><h2 class="panel-title">Experience Memory Log (${filtered.length} / ${expPatterns.totalRecords})</h2></div>
          <div class="grid-4" style="margin-bottom:12px">
            <select class="select-field" id="sel-exp-status">
              <option value="all" ${this.expFilter.status === 'all' ? 'selected' : ''}>Status: All</option>
              <option value="success" ${this.expFilter.status === 'success' ? 'selected' : ''}>Success Only</option>
              <option value="failed" ${this.expFilter.status === 'failed' ? 'selected' : ''}>Failed Only</option>
            </select>
            <select class="select-field" id="sel-exp-skill">
              <option value="all">Skill: All</option>
              ${skills.map((s) => `<option value="${esc(s.id)}" ${this.expFilter.taskType === s.id ? 'selected' : ''}>${esc(s.id)}</option>`).join('')}
            </select>
            <select class="select-field" id="sel-exp-err">
              <option value="all">Error: All</option>
              ${ERROR_CATEGORIES.map((e) => `<option value="${esc(e)}" ${this.expFilter.errorType === e ? 'selected' : ''}>${esc(e)}</option>`).join('')}
            </select>
            <label class="toggle-row" style="border:none;padding:6px">
              <span>Validated Only</span>
              <input type="checkbox" id="chk-exp-val" ${this.expFilter.onlyValidated ? 'checked' : ''} />
            </label>
          </div>
          ${filtered.length === 0 ? `<div class="notice">No experience records match current filter. Run Inference in Tab 4 to record experiences.</div>` : `
            <table class="data-table">
              <thead><tr><th>Skill / Strategy</th><th>Input</th><th>Response / Fix</th><th>Outcome</th><th>Actions</th></tr></thead>
              <tbody>
                ${filtered.slice(0, 25).map((r) => `
                  <tr>
                    <td class="mono">${esc(r.taskType)}<br/><span style="color:var(--text-muted)">${esc(r.strategyChosen)}</span></td>
                    <td style="max-width:220px;white-space:normal">${esc(r.input.slice(0, 90))}</td>
                    <td style="max-width:240px;white-space:normal">
                      ${this.editingExpId === r.id
                        ? `<input class="input-field" id="inp-exp-fix-${esc(r.id)}" value="${esc(r.suggestedFix || r.expectedTarget || r.modelResponse)}" />`
                        : esc((r.suggestedFix || r.modelResponse).slice(0, 80))}
                    </td>
                    <td>
                      <span class="${r.success ? 'status-ok' : 'status-err'}">${r.success ? 'PASS' : esc(r.errorType)}</span><br/>
                      <span style="font-size:.7rem;color:var(--text-muted)">${r.validatedForTraining ? 'Validated ✓' : 'Unverified'} · ${esc(r.splitOrigin)}</span>
                    </td>
                    <td>
                      <div class="btn-row">
                        ${this.editingExpId === r.id
                          ? `<button class="btn btn-primary" data-exp-save="${esc(r.id)}">Save ✓</button><button class="btn" data-exp-cancel="1">Cancel</button>`
                          : `<button class="btn" data-exp-approve="${esc(r.id)}">Approve/Fix</button><button class="btn btn-danger" data-exp-del="${esc(r.id)}">✕</button>`}
                      </div>
                    </td>
                  </tr>
                `).join('')}
              </tbody>
            </table>
          `}
        </div>
      </div>
    `;
  }

  renderBenchmarkTab() {
    const bm = this.lastBenchmarkComparison;
    const st = this.lastStudyAH;
    return `
      <div class="split-grid">
        <div style="display:flex;flex-direction:column;gap:16px">
          <div class="panel">
            <div class="panel-header"><h2 class="panel-title">APCA On vs Off Benchmark</h2></div>
            <div class="btn-row">
              <button class="btn btn-primary" id="btn-run-apca-bm">Evaluate Current Model (APCA On vs Off)</button>
            </div>
            ${bm ? `
              <div class="notice" style="margin-top:10px">
                <div><strong>APCA ON:</strong> Acc=${fmtPct(bm.withApca.overallAccuracy)} · Router=${fmtPct(bm.withApca.routerAccuracy)} · ECE=${fmtNum(bm.withApca.ece, 3)} · Tools=${fmtPct(bm.withApca.toolExecutionRate)}</div>
                <div><strong>APCA OFF:</strong> Acc=${fmtPct(bm.withoutApca.overallAccuracy)} · Router=${fmtPct(bm.withoutApca.routerAccuracy)} · ECE=${fmtNum(bm.withoutApca.ece, 3)} · PPL=${fmtNum(bm.withoutApca.perplexity, 2)}</div>
              </div>
            ` : ''}
          </div>

          <div class="panel">
            <div class="panel-header"><h2 class="panel-title">Scientific Study A–H</h2><span class="panel-subtitle">Multi-Seed + Stats</span></div>
            <div class="two-col-grid">
              <div class="control-group"><label class="control-label">Seeds (comma separated)</label><input class="input-field" id="inp-study-seeds" value="11,22,33" /></div>
              <div class="control-group"><label class="control-label">Epochs / Condition</label><input type="number" class="input-field" id="inp-study-epochs" value="4" min="1" max="30" /></div>
            </div>
            <div class="control-group">
              <label class="control-label">Conditions</label>
              <div style="display:flex;flex-direction:column;gap:4px">
                ${SCIENTIFIC_CONDITIONS.map((c) => `
                  <label style="display:flex;align-items:center;gap:6px;font-size:.8rem">
                    <input type="checkbox" class="chk-study-cond" value="${c.id}" ${['A', 'B', 'C', 'D', 'E', 'F', 'G', 'H'].includes(c.id) ? 'checked' : ''} />
                    ${esc(c.label)}
                  </label>
                `).join('')}
              </div>
            </div>
            <div class="btn-row" style="margin-bottom:8px">
              <button class="btn" id="btn-connect-qwen">Probe / Connect Qwen Engine</button>
              <button class="btn btn-primary" id="btn-run-study-ah" ${this.studyRunning ? 'disabled' : ''}>Run Study A–H</button>
            </div>
            <div class="notice" style="font-size:.76rem">
              Qwen Collaborator Status: <strong class="${this.qwenStatus.available ? 'status-ok' : 'status-warn'}">${this.qwenStatus.available ? `Connected (${esc(this.qwenStatus.modelName)})` : esc(this.qwenStatus.reason)}</strong>
            </div>
            <div class="mono" id="nlc-study-progress" style="margin-top:6px;font-size:.78rem;color:var(--accent-cyan)">${esc(this.studyProgressText)}</div>
          </div>

          <div class="panel">
            <div class="panel-header"><h2 class="panel-title">Self-Verification Suite (8 Tests)</h2><button class="btn" id="btn-run-selftests">Run 8 Tests</button></div>
            ${this.autoTestResults ? `
              <table class="data-table">
                <thead><tr><th>Test</th><th>Status</th><th class="num">ms</th><th>Details</th></tr></thead>
                <tbody>
                  ${this.autoTestResults.map((t) => `
                    <tr>
                      <td>${esc(t.name)}</td>
                      <td class="${t.passed ? 'status-ok' : 'status-err'}">${t.passed ? 'PASS' : 'FAIL'}</td>
                      <td class="num">${t.durationMs.toFixed(1)}</td>
                      <td style="white-space:normal">${esc(t.details)}</td>
                    </tr>
                  `).join('')}
                </tbody>
              </table>
            ` : `<div class="notice">Click <strong>Run 8 Tests</strong> to verify gradients, dynamic skill heads, anti-leakage, freezing, tools, long-context resume, experience isolation, and checkpoint roundtrip.</div>`}
          </div>
        </div>

        <div style="display:flex;flex-direction:column;gap:16px">
          ${st ? `
            <div class="panel">
              <div class="panel-header">
                <h2 class="panel-title">Scientific Study Report (${st.seeds.length} Seeds)</h2>
                <div class="btn-row">
                  <button class="btn" id="btn-export-study-json">Export JSON</button>
                  <button class="btn" id="btn-export-study-csv">Export CSV</button>
                </div>
              </div>
              ${this.renderStudyChartSVG(st)}
              <table class="data-table" style="margin-top:12px">
                <thead><tr><th>Condition</th><th>Status</th><th class="num">Acc (Mean ± SD)</th><th class="num">95% CI</th><th class="num">Router</th><th class="num">Cohen's d</th><th class="num">p (t / Wilc)</th></tr></thead>
                <tbody>
                  ${st.conditions.map((c) => c.status === 'completed' ? `
                    <tr>
                      <td><strong>${esc(c.label)}</strong></td>
                      <td class="status-ok">completed</td>
                      <td class="num">${fmtPct(c.accStats.mean)} ± ${fmtPct(c.accStats.sd)}</td>
                      <td class="num">[${fmtPct(c.accStats.ci95Low)}, ${fmtPct(c.accStats.ci95High)}]</td>
                      <td class="num">${fmtPct(c.routerAccMean)}</td>
                      <td class="num">${c.statVsA ? c.statVsA.cohensD.toFixed(2) : '—'}</td>
                      <td class="num">${c.statVsA ? `${c.statVsA.pValue.toFixed(4)} / ${c.statVsA.wilcoxonP.toFixed(4)}` : '—'}</td>
                    </tr>
                  ` : `
                    <tr>
                      <td><strong>${esc(c.label)}</strong></td>
                      <td class="status-warn">unavailable</td>
                      <td colspan="5" style="white-space:normal">${esc(c.unavailableReason)}</td>
                    </tr>
                  `).join('')}
                </tbody>
              </table>
              <div class="notice" style="margin-top:10px">
                Leakage Verified: <strong>${st.leakageVerified}</strong> · Train=${st.trainSize}, Val=${st.valSize}, Test=${st.testSize} ·
                ${st.seeds.length < 15 ? `Note: n=${st.seeds.length} seeds (<15); statistical p-values should be interpreted as exploratory unless ≥15 seeds are run.` : 'Sample size sufficient for asymptotic CI.'}
              </div>
            </div>
          ` : `<div class="panel"><div class="notice">Configure conditions A–H and seeds on the left to run a controlled multi-seed study.</div></div>`}

          ${bm ? `
            <div class="panel">
              <div class="panel-header"><h2 class="panel-title">Per-Skill Breakdown (APCA ON)</h2></div>
              <table class="data-table">
                <thead><tr><th>Skill</th><th class="num">N</th><th class="num">Task Acc</th><th class="num">Router Acc</th><th class="num">Confidence</th><th class="num">ms</th></tr></thead>
                <tbody>
                  ${bm.withApca.skillMetrics.map((m) => `
                    <tr>
                      <td class="mono">${esc(m.skill)}</td>
                      <td class="num">${m.n}</td>
                      <td class="num">${fmtPct(m.taskAccuracy)}</td>
                      <td class="num">${fmtPct(m.routerAccuracy)}</td>
                      <td class="num">${fmtPct(m.meanConfidence)}</td>
                      <td class="num">${m.avgLatencyMs.toFixed(1)}</td>
                    </tr>
                  `).join('')}
                </tbody>
              </table>
            </div>
          ` : ''}
        </div>
      </div>
    `;
  }

  // ---- DOM Event Binding ----
  bindEvents() {
    this.root.querySelectorAll('[data-tab]').forEach((btn) => {
      btn.addEventListener('click', () => {
        this.activeTab = btn.dataset.tab;
        this.render();
      });
    });

    const toggleSp = this.root.querySelector('#btn-toggle-spatial');
    toggleSp?.addEventListener('click', () => {
      this.spatialOpen = !this.spatialOpen;
      document.body.classList.toggle('spatial-open', this.spatialOpen);
      this.render();
    });
    this.root.querySelector('#btn-close-spatial')?.addEventListener('click', () => {
      this.spatialOpen = false;
      document.body.classList.remove('spatial-open');
      this.render();
    });

    // Tab 1: Architecture & Skills
    this.root.querySelectorAll('[data-preset]').forEach((b) => b.addEventListener('click', () => this.switchPreset(b.dataset.preset)));
    this.root.querySelectorAll('[data-scale-preset]').forEach((b) => b.addEventListener('click', () => this.scalePreset(b.dataset.scalePreset)));
    this.root.querySelector('#btn-reprobe')?.addEventListener('click', async () => { await this.runHardwareProbe(); this.render(); });
    this.root.querySelectorAll('[data-ablation]').forEach((chk) => {
      chk.addEventListener('change', () => {
        this.model.setAblation({ ...this.model.ablation, [chk.dataset.ablation]: chk.checked });
        this.render();
      });
    });
    this.root.querySelector('#btn-register-skill')?.addEventListener('click', () => {
      this.registerCustomSkill({
        id: this.root.querySelector('#inp-skill-id')?.value,
        label: this.root.querySelector('#inp-skill-label')?.value,
        domain: this.root.querySelector('#inp-skill-domain')?.value,
        subLabelsRaw: this.root.querySelector('#inp-skill-subs')?.value,
        supportsTools: this.root.querySelector('#inp-skill-tools')?.checked,
      });
    });

    // Tab 2: Datasets
    this.root.querySelector('#inp-ds-file')?.addEventListener('change', async (ev) => {
      const file = ev.target.files?.[0];
      if (!file) return;
      this.rawImportText = await file.text();
      this.importPreview = await this.datasetManager.previewImport(this.rawImportText, this.model.tokenizer, {
        name: file.name.replace(/\.[^.]+$/, ''),
        defaultTaskType: this.root.querySelector('#inp-ds-skill')?.value || undefined,
        defaultDomain: this.root.querySelector('#inp-ds-domain')?.value || undefined,
      });
      this.render();
    });
    this.root.querySelectorAll('[data-fetch-ds]').forEach((btn) => {
      btn.addEventListener('click', async () => {
        try {
          const resp = await fetch(btn.dataset.fetchDs);
          this.rawImportText = await resp.text();
          this.importPreview = await this.datasetManager.previewImport(this.rawImportText, this.model.tokenizer, {
            name: btn.textContent.trim(),
          });
          this.setNotice(`Loaded ${btn.textContent.trim()} into preview (${this.importPreview.validExamples.length} valid samples).`, 'ok');
        } catch (e) {
          this.setNotice(`Failed to fetch dataset: ${e.message}`, 'warn');
        }
        this.render();
      });
    });
    this.root.querySelector('#btn-preview-ds')?.addEventListener('click', async () => {
      this.rawImportText = this.root.querySelector('#inp-ds-raw')?.value ?? '';
      this.importPreview = await this.datasetManager.previewImport(this.rawImportText, this.model.tokenizer, {
        name: this.root.querySelector('#inp-ds-name')?.value,
        defaultTaskType: this.root.querySelector('#inp-ds-skill')?.value || undefined,
        defaultDomain: this.root.querySelector('#inp-ds-domain')?.value || undefined,
      });
      this.render();
    });
    this.root.querySelector('#btn-save-ds')?.addEventListener('click', async () => {
      const raw = this.root.querySelector('#inp-ds-raw')?.value ?? this.rawImportText;
      const targetVal = this.root.querySelector('#inp-ds-target')?.value;
      const res = await this.datasetManager.saveImportedDataset(raw, this.model.tokenizer, {
        name: this.root.querySelector('#inp-ds-name')?.value,
        targetDatasetId: targetVal && targetVal !== '__new__' ? targetVal : undefined,
        defaultTaskType: this.root.querySelector('#inp-ds-skill')?.value || undefined,
        defaultDomain: this.root.querySelector('#inp-ds-domain')?.value || undefined,
      });
      if (res.saved) {
        this.inspectDatasetId = res.dataset.id;
        this.selectedTrainDatasetId = res.dataset.id;
        this.setNotice(`Saved "${res.dataset.name}" v${res.dataset.version} (SHA-256: ${res.dataset.fingerprint.slice(0, 12)}…).`, 'ok');
      } else {
        this.setNotice(`Import failed: ${res.errors.join('; ')}`, 'warn');
      }
      this.render();
    });
    this.root.querySelectorAll('[data-inspect-ds]').forEach((b) => b.addEventListener('click', () => { this.inspectDatasetId = b.dataset.inspectDs; this.render(); }));
    this.root.querySelectorAll('[data-export-ds]').forEach((b) => b.addEventListener('click', () => downloadFile(`${b.dataset.exportDs}.json`, this.datasetManager.exportDatasetJSON(b.dataset.exportDs))));
    this.root.querySelectorAll('[data-rollback-ds]').forEach((b) => b.addEventListener('click', async () => { await this.datasetManager.rollbackDataset(b.dataset.rollbackDs); this.setNotice('Rolled back dataset version.', 'ok'); this.render(); }));
    this.root.querySelectorAll('[data-delete-ds]').forEach((b) => b.addEventListener('click', async () => { await this.datasetManager.deleteDataset(b.dataset.deleteDs); this.render(); }));
    this.root.querySelector('#btn-crud-add')?.addEventListener('click', async (ev) => {
      const dsId = ev.target.dataset.dsId;
      const input = this.root.querySelector('#inp-crud-input')?.value?.trim();
      const target = this.root.querySelector('#inp-crud-target')?.value?.trim() ?? '';
      const split = this.root.querySelector('#inp-crud-split')?.value ?? 'train';
      if (!input) return;
      await this.datasetManager.addOrUpdateSample(dsId, { input, target, split });
      this.setNotice('Added sample and bumped dataset version.', 'ok');
      this.render();
    });
    this.root.querySelectorAll('[data-del-sample]').forEach((b) => b.addEventListener('click', async () => {
      await this.datasetManager.deleteSample(b.dataset.dsId, b.dataset.delSample);
      this.render();
    }));

    // Tab 3: Training
    this.root.querySelector('#sel-tr-ds')?.addEventListener('change', (e) => { this.selectedTrainDatasetId = e.target.value; this.render(); });
    this.root.querySelector('#sel-tr-skill-filter')?.addEventListener('change', (e) => { this.selectedTrainSkillFilter = e.target.value; this.render(); });
    this.root.querySelector('#sel-tr-scope')?.addEventListener('change', (e) => { this.trainConfig.trainingScope = e.target.value; this.render(); });
    this.root.querySelector('#sel-tr-target-skill')?.addEventListener('change', (e) => { this.trainConfig.targetSkillId = e.target.value; });
    const bindNum = (id, key, isInt = false) => {
      this.root.querySelector(id)?.addEventListener('change', (e) => {
        const v = Number(e.target.value);
        if (Number.isFinite(v)) this.trainConfig[key] = isInt ? Math.round(v) : v;
      });
    };
    bindNum('#inp-tr-epochs', 'epochs', true);
    bindNum('#inp-tr-batch', 'batchSize', true);
    bindNum('#inp-tr-lr', 'learningRate');
    bindNum('#inp-tr-patience', 'earlyStoppingPatience', true);
    bindNum('#inp-tr-skw', 'skillWeight');
    bindNum('#inp-tr-ewc', 'ewcWeight');
    this.root.querySelector('#btn-start-train')?.addEventListener('click', () => void this.startTraining());
    this.root.querySelector('#btn-cancel-train')?.addEventListener('click', () => this.cancelTraining());
    this.root.querySelector('#btn-save-ckpt')?.addEventListener('click', () => void this.saveCheckpoint(this.root.querySelector('#inp-ckpt-name')?.value, this.root.querySelector('#inp-ckpt-notes')?.value));
    this.root.querySelector('#inp-import-ckpt')?.addEventListener('change', async (ev) => {
      const f = ev.target.files?.[0];
      if (f) await this.importCheckpointFile(await f.text());
    });
    this.root.querySelectorAll('[data-cmp-ckpt]').forEach((chk) => {
      chk.addEventListener('change', () => {
        const id = chk.dataset.cmpCkpt;
        if (chk.checked) this.compareSelection = [...this.compareSelection.slice(-1), id];
        else this.compareSelection = this.compareSelection.filter((x) => x !== id);
      });
    });
    this.root.querySelector('#btn-compare-ckpts')?.addEventListener('click', () => void this.compareSelectedCheckpoints());
    this.root.querySelectorAll('[data-load-ckpt]').forEach((b) => b.addEventListener('click', () => void this.loadCheckpoint(b.dataset.loadCkpt, false)));
    this.root.querySelectorAll('[data-resume-ckpt]').forEach((b) => b.addEventListener('click', () => void this.loadCheckpoint(b.dataset.resumeCkpt, true)));
    this.root.querySelectorAll('[data-export-ckpt]').forEach((b) => b.addEventListener('click', () => void this.exportCheckpoint(b.dataset.exportCkpt)));
    this.root.querySelectorAll('[data-del-ckpt]').forEach((b) => b.addEventListener('click', async () => { await this.checkpointStore.remove(b.dataset.delCkpt); await this.refreshCheckpoints(); this.render(); }));

    // Tab 4: Inference
    this.root.querySelector('#sel-inf-skill')?.addEventListener('change', (e) => { this.forcedSkillId = e.target.value; });
    this.root.querySelector('#chk-inf-apca')?.addEventListener('change', (e) => { this.inferenceAPCAEnabled = e.target.checked; });
    this.root.querySelector('#btn-run-pipeline')?.addEventListener('click', () => {
      const p = this.root.querySelector('#inp-inf-prompt')?.value ?? '';
      const c = this.root.querySelector('#inp-inf-context')?.value ?? '';
      void this.runInferencePipeline(p, c);
    });
    this.root.querySelector('#btn-expand-vocab')?.addEventListener('click', () => {
      const p = this.root.querySelector('#inp-inf-prompt')?.value ?? '';
      const c = this.root.querySelector('#inp-inf-context')?.value ?? '';
      const added = this.model.expandVocabularyFromCorpus([p, c].filter(Boolean), 64);
      this.setNotice(`Expanded BPE vocabulary non-destructively by +${added} tokens (total ${this.model.tokenizer.vocabSize}).`, 'ok');
      this.render();
    });
    this.root.querySelector('#btn-lc-step')?.addEventListener('click', () => void this.stepOrResumeLongContext(1));
    this.root.querySelector('#btn-lc-resume')?.addEventListener('click', () => void this.stepOrResumeLongContext(Infinity));
    this.root.querySelector('#btn-lc-pause')?.addEventListener('click', () => { this.longContextCancelled = true; });
    this.root.querySelector('#btn-fb-pos')?.addEventListener('click', () => void this.submitInferenceFeedback(1));
    this.root.querySelector('#btn-fb-neg')?.addEventListener('click', () => void this.submitInferenceFeedback(-1));

    // Tab 5: Experience
    this.root.querySelector('#sel-exp-status')?.addEventListener('change', (e) => { this.expFilter.status = e.target.value; this.render(); });
    this.root.querySelector('#sel-exp-skill')?.addEventListener('change', (e) => { this.expFilter.taskType = e.target.value; this.render(); });
    this.root.querySelector('#sel-exp-err')?.addEventListener('change', (e) => { this.expFilter.errorType = e.target.value; this.render(); });
    this.root.querySelector('#chk-exp-val')?.addEventListener('change', (e) => { this.expFilter.onlyValidated = e.target.checked; this.render(); });
    this.root.querySelector('#btn-train-from-exp')?.addEventListener('click', async () => {
      const splits = this.datasetManager.getSplits(this.selectedTrainDatasetId);
      this.lastExpTrainOutcome = await this.experienceSystem.trainFromExperiences(this.model, this.trainer, splits.val, { epochs: 3 });
      this.render();
    });
    this.root.querySelector('#btn-export-exp')?.addEventListener('click', () => downloadFile('ycca-nlc-experience-v55.json', this.experienceSystem.exportJSON()));
    this.root.querySelectorAll('[data-exp-approve]').forEach((b) => b.addEventListener('click', () => {
      this.editingExpId = b.dataset.expApprove;
      this.render();
    }));
    this.root.querySelectorAll('[data-exp-cancel]').forEach((b) => b.addEventListener('click', () => {
      this.editingExpId = null;
      this.render();
    }));
    this.root.querySelectorAll('[data-exp-save]').forEach((b) => b.addEventListener('click', async () => {
      const id = b.dataset.expSave;
      const fix = this.root.querySelector(`#inp-exp-fix-${id}`)?.value ?? '';
      await this.experienceSystem.updateExperience(id, {
        suggestedFix: fix,
        expectedTarget: fix,
        validatedForTraining: true,
        success: true,
      });
      this.editingExpId = null;
      this.setNotice('Experience verified and queued for Experience-to-Training replay.', 'ok');
      this.render();
    }));
    this.root.querySelectorAll('[data-exp-del]').forEach((b) => b.addEventListener('click', async () => {
      await this.experienceSystem.deleteExperience(b.dataset.expDel);
      this.render();
    }));

    // Tab 6: Benchmark Lab
    this.root.querySelector('#btn-run-apca-bm')?.addEventListener('click', () => void this.runApcaComparisonBenchmark());
    this.root.querySelector('#btn-connect-qwen')?.addEventListener('click', async () => {
      this.qwenStatus = await this.qwenClient.connectIframe();
      this.render();
    });
    this.root.querySelector('#btn-run-study-ah')?.addEventListener('click', () => {
      const seeds = this.root.querySelector('#inp-study-seeds')?.value;
      const epochs = this.root.querySelector('#inp-study-epochs')?.value;
      const conds = Array.from(this.root.querySelectorAll('.chk-study-cond:checked')).map((c) => c.value);
      void this.runControlledStudy(seeds, epochs, conds);
    });
    this.root.querySelector('#btn-export-study-json')?.addEventListener('click', () => {
      if (this.lastStudyAH) downloadFile('ycca-nlc-study-v55.json', JSON.stringify(this.lastStudyAH, null, 2));
    });
    this.root.querySelector('#btn-export-study-csv')?.addEventListener('click', () => {
      if (this.lastStudyAH) downloadFile('ycca-nlc-study-v55.csv', exportStudyToCSV(this.lastStudyAH), 'text/csv');
    });
    this.root.querySelector('#btn-run-selftests')?.addEventListener('click', async () => {
      this.autoTestResults = await runAutomatedVerificationTests();
      this.render();
    });
  }

  // ---- Spatial Architecture Visualizer ----
  startSpatialAnimation() {
    const canvas = this.root.querySelector('#nlc-spatial-canvas');
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    let t = 0;
    const draw = () => {
      if (!this.spatialOpen) return;
      const rect = canvas.getBoundingClientRect();
      if (canvas.width !== rect.width || canvas.height !== rect.height) {
        canvas.width = Math.max(320, rect.width);
        canvas.height = Math.max(240, rect.height);
      }
      const W = canvas.width, H = canvas.height;
      ctx.fillStyle = '#07090e';
      ctx.fillRect(0, 0, W, H);
      t += 0.025;

      const skills = this.model.listSkills();
      const coreNodes = [
        { label: 'BPE Tokenizer', x: W * 0.14, y: H * 0.5, color: '#06b6d4' },
        { label: 'Context Transformer', x: W * 0.30, y: H * 0.36, color: '#38bdf8' },
        { label: 'Recurrent + Memory', x: W * 0.30, y: H * 0.64, color: '#a855f7' },
        { label: 'SkillRouter', x: W * 0.50, y: H * 0.50, color: '#f59e0b' },
      ];
      const skillNodes = skills.map((s, idx) => ({
        label: s.id,
        x: W * 0.72,
        y: H * (0.14 + (0.72 * idx) / Math.max(1, skills.length - 1)),
        color: '#10b981',
      }));
      const outNodes = [
        { label: 'Tools & Verifier', x: W * 0.90, y: H * 0.34, color: '#22d3ee' },
        { label: 'APCA & Experience', x: W * 0.90, y: H * 0.66, color: '#f43f5e' },
      ];

      ctx.lineWidth = 1.4;
      for (let i = 0; i < coreNodes.length - 1; i++) {
        ctx.strokeStyle = 'rgba(6,182,212,0.35)';
        ctx.beginPath();
        ctx.moveTo(coreNodes[i].x, coreNodes[i].y);
        ctx.lineTo(coreNodes[3].x, coreNodes[3].y);
        ctx.stroke();
      }
      for (const sn of skillNodes) {
        ctx.strokeStyle = 'rgba(16,185,129,0.35)';
        ctx.beginPath();
        ctx.moveTo(coreNodes[3].x, coreNodes[3].y);
        ctx.lineTo(sn.x, sn.y);
        ctx.stroke();
        for (const on of outNodes) {
          ctx.strokeStyle = 'rgba(148,163,184,0.22)';
          ctx.beginPath();
          ctx.moveTo(sn.x, sn.y);
          ctx.lineTo(on.x, on.y);
          ctx.stroke();
        }
      }

      for (const n of [...coreNodes, ...skillNodes, ...outNodes]) {
        const pulse = 10 + Math.sin(t * 2 + n.x * 0.01) * 2.5;
        ctx.fillStyle = n.color;
        ctx.beginPath();
        ctx.arc(n.x, n.y, pulse, 0, Math.PI * 2);
        ctx.fill();
        ctx.fillStyle = '#f1f5f9';
        ctx.font = '12px JetBrains Mono, monospace';
        ctx.textAlign = 'center';
        ctx.fillText(n.label, n.x, n.y + 24);
      }

      this.spatialRaf = requestAnimationFrame(draw);
    };
    this.spatialRaf = requestAnimationFrame(draw);
  }

  stopSpatialAnimation() {
    if (this.spatialRaf) cancelAnimationFrame(this.spatialRaf);
    this.spatialRaf = null;
  }
}

export function mountNLCLabApp(rootElement) {
  return new NLCLabApp(rootElement);
}
