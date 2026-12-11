/**
 * YCCA / NLC v5.5 — Dedicated ES Module Web Worker
 * Runs real backpropagation training, hardware probing, and non-blocking benchmarks off the main UI thread.
 * Author: Alireza Pourhossein Yazdi
 */
'use strict';

import {
  NLCModel,
  NLCTrainer,
  AdamWOptimizer,
  hardwareProbe,
  DEFAULT_ABLATION,
  DEFAULT_TRAIN_CONFIG,
} from './nlc-core-v55.js';

let activeCancelled = false;

self.onmessage = async (event) => {
  const msg = event.data;
  if (!msg || typeof msg !== 'object') return;

  if (msg.type === 'cancel') {
    activeCancelled = true;
    return;
  }

  if (msg.type === 'probeHardware') {
    const report = await hardwareProbe.probeHardware();
    self.postMessage({ type: 'hardwareReport', id: msg.id, report });
    return;
  }

  if (msg.type === 'train') {
    activeCancelled = false;
    try {
      const model = msg.modelState
        ? NLCModel.deserializeState(msg.modelState)
        : new NLCModel(msg.preset ?? 'small', msg.ablation ?? DEFAULT_ABLATION, msg.seed ?? 202604);

      const optimizer = new AdamWOptimizer(model.getTrainableParameters(false));
      if (msg.optimizerState) {
        optimizer.importMoments(msg.optimizerState);
      }

      const trainer = new NLCTrainer(model, optimizer);
      if (Array.isArray(msg.history)) trainer.history = [...msg.history];

      const cfg = { ...DEFAULT_TRAIN_CONFIG, ...(msg.config ?? {}) };
      const result = trainer.train(msg.trainExamples ?? [], msg.valExamples ?? [], cfg, {
        shouldCancel: () => activeCancelled,
        onStepComplete: (step, totalSteps, loss) => {
          self.postMessage({ type: 'step', id: msg.id, step, totalSteps, loss });
        },
        onEpochComplete: (epochPoint) => {
          self.postMessage({ type: 'epoch', id: msg.id, point: epochPoint });
        },
      });

      const serializedModel = model.serializeState();
      const serializedOptimizer = trainer.optimizer.exportMoments();
      self.postMessage({
        type: 'trainDone',
        id: msg.id,
        modelState: serializedModel,
        optimizerState: serializedOptimizer,
        history: result.history,
        forgetting: result.forgetting,
        overfittingDetected: result.overfittingDetected,
        earlyStopped: result.earlyStopped,
        cancelled: result.cancelled,
        durationMs: result.durationMs,
      });
    } catch (err) {
      self.postMessage({
        type: 'error',
        id: msg.id,
        message: err instanceof Error ? err.message : String(err),
      });
    }
  }
};
