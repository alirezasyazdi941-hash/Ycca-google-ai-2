/**
 * YCCA / NLC v5.5 — Experience Memory, Error Taxonomy, Replay Buffer & Experience-to-Training Pipeline
 * Strictly separates Experience Memory (storage/retrieval) from Experience-to-Training (parameter updates).
 * Never treats self-confirmed responses as ground truth without deterministic verification or user approval.
 * Author: Alireza Pourhossein Yazdi
 */
'use strict';

import { DEFAULT_TRAIN_CONFIG } from './nlc-core-v55.js';

const EXP_DB_NAME = 'ycca-nlc-v55-experience';
const EXP_STORE = 'experiences';

export const ERROR_CATEGORIES = [
  'none',
  'numeric_error',
  'unit_mismatch',
  'syntax_error',
  'test_failure',
  'hallucination_unsupported',
  'ungrounded_answer',
  'scientific_inaccuracy',
  'high_uncertainty_ood',
  'prediction_mismatch',
  'tool_missing',
  'incomplete_context',
];

export class ExperienceLearningSystem {
  constructor() {
    this.records = [];
    this.maxRecords = 600;
    this.db = null;
  }

  async openDB() {
    if (typeof indexedDB === 'undefined') return null;
    if (this.db) return this.db;
    return new Promise((resolve) => {
      try {
        const req = indexedDB.open(EXP_DB_NAME, 1);
        req.onupgradeneeded = () => {
          if (!req.result.objectStoreNames.contains(EXP_STORE)) {
            req.result.createObjectStore(EXP_STORE, { keyPath: 'id' });
          }
        };
        req.onsuccess = () => {
          this.db = req.result;
          resolve(this.db);
        };
        req.onerror = () => resolve(null);
      } catch {
        resolve(null);
      }
    });
  }

  async loadFromStorage() {
    const db = await this.openDB();
    if (!db) return this.records;
    return new Promise((resolve) => {
      try {
        const tx = db.transaction(EXP_STORE, 'readonly').objectStore(EXP_STORE).getAll();
        tx.onsuccess = () => {
          this.records = (tx.result ?? []).sort((a, b) => (b.timestamp ?? 0) - (a.timestamp ?? 0));
          resolve(this.records);
        };
        tx.onerror = () => resolve(this.records);
      } catch {
        resolve(this.records);
      }
    });
  }

  async persistRecord(rec) {
    const db = await this.openDB();
    if (!db) return;
    return new Promise((resolve) => {
      try {
        const tx = db.transaction(EXP_STORE, 'readwrite').objectStore(EXP_STORE).put(rec);
        tx.oncomplete = () => resolve(true);
        tx.onerror = () => resolve(false);
      } catch {
        resolve(false);
      }
    });
  }

  async recordExperience(entry) {
    const rec = {
      id: entry.id ?? `exp_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 6)}`,
      timestamp: entry.timestamp ?? Date.now(),
      input: String(entry.input ?? ''),
      context: String(entry.context ?? ''),
      taskType: entry.taskType ?? 'language_understanding',
      domain: entry.domain ?? 'general_concept',
      language: entry.language ?? 'en',
      strategyChosen: entry.strategyChosen ?? 'direct_neural',
      apcaUsed: Boolean(entry.apcaUsed),
      modelResponse: String(entry.modelResponse ?? ''),
      expectedTarget: entry.expectedTarget !== undefined ? String(entry.expectedTarget) : '',
      verificationResult: entry.verificationResult ?? { method: 'none', verified: false, score: 0 },
      success: Boolean(entry.success),
      errorType: entry.errorType ?? (entry.success ? 'none' : 'prediction_mismatch'),
      confidence: Number.isFinite(Number(entry.confidence)) ? Number(entry.confidence) : 0.5,
      latencyMs: Number.isFinite(Number(entry.latencyMs)) ? Number(entry.latencyMs) : 0,
      computeCost: Number.isFinite(Number(entry.computeCost)) ? Number(entry.computeCost) : 1,
      modelVersion: entry.modelVersion ?? 'ycca-nlc/5.5',
      checkpointId: entry.checkpointId ?? null,
      suggestedFix: String(entry.suggestedFix ?? ''),
      retryResult: entry.retryResult ?? null,
      // Guard: self-confirmed outputs NEVER auto-promote to ground truth; require deterministic verifier or explicit human approval.
      validatedForTraining: Boolean(entry.humanApproved) || (Boolean(entry.deterministicVerified) && Boolean(entry.expectedTarget)),
      splitOrigin: entry.splitOrigin ?? 'live_session', // 'train' | 'live_session' | 'validation' | 'test'
      replayedCount: entry.replayedCount ?? 0,
    };

    this.records.unshift(rec);
    if (this.records.length > this.maxRecords) this.records.length = this.maxRecords;
    await this.persistRecord(rec);
    return rec;
  }

  async updateExperience(id, patch) {
    const rec = this.records.find((r) => r.id === id);
    if (!rec) return null;
    Object.assign(rec, patch);
    await this.persistRecord(rec);
    return rec;
  }

  async deleteExperience(id) {
    this.records = this.records.filter((r) => r.id !== id);
    const db = await this.openDB();
    if (db) {
      await new Promise((resolve) => {
        try {
          const tx = db.transaction(EXP_STORE, 'readwrite').objectStore(EXP_STORE).delete(id);
          tx.oncomplete = () => resolve(true);
          tx.onerror = () => resolve(false);
        } catch {
          resolve(false);
        }
      });
    }
  }

  queryExperiences(filter = {}) {
    return this.records.filter((r) => {
      if (filter.status === 'success' && !r.success) return false;
      if (filter.status === 'failed' && r.success) return false;
      if (filter.taskType && filter.taskType !== 'all' && r.taskType !== filter.taskType) return false;
      if (filter.errorType && filter.errorType !== 'all' && r.errorType !== filter.errorType) return false;
      if (filter.onlyValidated && !r.validatedForTraining) return false;
      return true;
    });
  }

  /**
   * Computes recurring error patterns and per-task past success rates (excluding test/val to prevent leakage).
   */
  analyzePatterns(allowedOrigins = ['train', 'live_session']) {
    const eligible = this.records.filter((r) => allowedOrigins.includes(r.splitOrigin));
    const byTask = new Map();
    const errorCounts = new Map();

    for (const r of eligible) {
      if (!byTask.has(r.taskType)) byTask.set(r.taskType, { total: 0, success: 0, recentErrors: 0 });
      const t = byTask.get(r.taskType);
      t.total++;
      if (r.success) t.success++;
      else t.recentErrors++;

      if (!r.success && r.errorType && r.errorType !== 'none') {
        const key = `${r.taskType}::${r.errorType}`;
        errorCounts.set(key, {
          taskType: r.taskType,
          errorType: r.errorType,
          count: (errorCounts.get(key)?.count ?? 0) + 1,
          latestExample: r.input.slice(0, 80),
        });
      }
    }

    const recurringErrors = Array.from(errorCounts.values()).sort((a, b) => b.count - a.count);
    const taskStats = {};
    for (const [k, v] of byTask.entries()) {
      taskStats[k] = {
        total: v.total,
        successRate: v.total > 0 ? v.success / v.total : 0.5,
        errorRate: v.total > 0 ? v.recentErrors / v.total : 0,
      };
    }

    return {
      totalRecords: this.records.length,
      eligibleForTraining: eligible.filter((r) => r.validatedForTraining).length,
      recurringErrors,
      taskStats,
    };
  }

  /**
   * Selects Replay Buffer (hard/corrected examples) + Controlled Old Experience Review.
   * Strictly blocks validation/test origin records from entering training.
   */
  buildReplayTrainingSet(maxHard = 16, maxOldReview = 8) {
    const safePool = this.records.filter(
      (r) => r.validatedForTraining && (r.splitOrigin === 'train' || r.splitOrigin === 'live_session') && (r.expectedTarget || r.suggestedFix)
    );

    const hard = safePool
      .filter((r) => !r.success || r.confidence < 0.65)
      .slice(0, maxHard);
    const oldReview = safePool
      .filter((r) => r.success && r.confidence >= 0.65)
      .slice(0, maxOldReview);

    const selected = [...hard, ...oldReview];
    const examples = selected.map((r) => ({
      id: `replay_${r.id}`,
      task_type: r.taskType,
      domain: r.domain,
      language: r.language,
      difficulty: r.success ? 2 : 4,
      input: r.input,
      context: r.context,
      target: r.suggestedFix || r.expectedTarget,
      source: { dataset: 'experience_replay_buffer', license: 'internal_verified' },
      split: 'train',
      _sourceExpId: r.id,
    }));

    return {
      examples,
      hardCount: hard.length,
      reviewCount: oldReview.length,
      blockedEvalCount: this.records.filter((r) => r.splitOrigin === 'test' || r.splitOrigin === 'validation').length,
    };
  }

  /**
   * Part 2: Experience-to-Training — converts validated experiences into real gradient updates.
   */
  async trainFromExperiences(model, trainer, valExamples = [], opts = {}) {
    const replay = this.buildReplayTrainingSet(opts.maxHard ?? 16, opts.maxOldReview ?? 8);
    if (replay.examples.length === 0) {
      return {
        ran: false,
        reason: 'No validated train/live_session experiences available for replay training. Approve experiences or run verified training first.',
        replay,
      };
    }

    const beforeVal = trainer.evaluateValidation(valExamples, opts.maxSeqLen ?? 64);
    const trainRes = trainer.train(replay.examples, valExamples, {
      ...DEFAULT_TRAIN_CONFIG,
      epochs: opts.epochs ?? 3,
      batchSize: Math.min(4, replay.examples.length),
      learningRate: opts.learningRate ?? 0.0015,
      trainingScope: opts.trainingScope ?? 'fine_tune',
      ewcWeight: opts.ewcWeight ?? 0.02,
    });
    const afterVal = trainer.evaluateValidation(valExamples, opts.maxSeqLen ?? 64);

    for (const ex of replay.examples) {
      const rec = this.records.find((r) => r.id === ex._sourceExpId);
      if (rec) {
        rec.replayedCount = (rec.replayedCount ?? 0) + 1;
        await this.persistRecord(rec);
      }
    }

    return {
      ran: true,
      replay,
      beforeVal,
      afterVal,
      valLossDelta: afterVal.valLoss - beforeVal.valLoss,
      skillAccDelta: afterVal.skillAccuracy - beforeVal.skillAccuracy,
      trainResult: trainRes,
    };
  }

  exportJSON() {
    return JSON.stringify({
      schemaVersion: 'ycca-nlc-experience/v5.5',
      exportedAt: new Date().toISOString(),
      records: this.records,
    }, null, 2);
  }
}
