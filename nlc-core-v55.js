/**
 * YCCA / NLC v5.5 — Shared Neural Core, Autograd, Tokenizer, Skill Router,
 * Task-Specific Neural Heads, Selective Freezing, Causal LM Generation & Checkpointing.
 * Author: Alireza Pourhossein Yazdi
 */
'use strict';

export const NLC_ARCH_VERSION = 'ycca-nlc/5.5';
export const TOKENIZER_VERSION = 'bpe-enfa/1.1';

export const HARDWARE_MEMORY_REQUIREMENTS_MB = {
  small: 44,
  medium: 230,
  large: 510,
  xl: 810,
};

export class HardwareProbe {
  constructor() {
    this.gpuDevice = null;
    this.gpuPipeline = null;
    this.cachedReport = null;
  }

  async probeHardware(reqs = HARDWARE_MEMORY_REQUIREMENTS_MB) {
    let webGpuAvailable = false;
    let webGpuAdapterInfo = 'Unavailable (CPU TypedArray fallback active)';
    let maxBufferSizeMB = null;
    let maxStorageBindingMB = null;

    if (typeof navigator !== 'undefined' && 'gpu' in navigator && navigator.gpu) {
      try {
        const adapter = await navigator.gpu.requestAdapter();
        if (adapter) {
          webGpuAvailable = true;
          maxBufferSizeMB = Math.round(adapter.limits.maxBufferSize / (1024 * 1024));
          maxStorageBindingMB = Math.round(adapter.limits.maxStorageBufferBindingSize / (1024 * 1024));
          const info = adapter.info;
          webGpuAdapterInfo = info
            ? `${info.vendor ?? 'GPU'} (${info.architecture ?? 'WebGPU'})`
            : 'WebGPU Adapter Ready';
          if (!this.gpuDevice) {
            this.gpuDevice = await adapter.requestDevice();
          }
        }
      } catch {
        webGpuAvailable = false;
      }
    }

    const wasmSimdSupported = await this.checkWasmSimd();
    const nav = typeof navigator !== 'undefined' ? navigator : {};
    const deviceMemoryGB = typeof nav.deviceMemory === 'number' ? nav.deviceMemory : null;
    const hardwareConcurrency =
      typeof navigator !== 'undefined' && typeof navigator.hardwareConcurrency === 'number'
        ? navigator.hardwareConcurrency
        : 2;
    const indexedDbAvailable = typeof indexedDB !== 'undefined';

    let storageQuotaMB = null;
    let storageUsageMB = null;
    if (typeof navigator !== 'undefined' && navigator.storage?.estimate) {
      try {
        const est = await navigator.storage.estimate();
        if (typeof est.quota === 'number') storageQuotaMB = Math.round(est.quota / (1024 * 1024));
        if (typeof est.usage === 'number') storageUsageMB = Math.round(est.usage / (1024 * 1024));
      } catch {
        storageQuotaMB = null;
      }
    }

    const totalHeapCapMB = deviceMemoryGB !== null ? deviceMemoryGB * 1024 : 4096;
    const safeBudgetMB = Math.min(totalHeapCapMB * 0.25, 1024);

    const evaluatePreset = (preset) => {
      const reqMB = reqs[preset] ?? 44;
      const weightMB = reqMB / 3;
      const canAllocate = weightMB <= safeBudgetMB && (maxBufferSizeMB === null || weightMB <= maxBufferSizeMB);
      const canTrain = reqMB <= safeBudgetMB && (maxStorageBindingMB === null || weightMB <= maxStorageBindingMB);
      let reason = 'Within browser memory and compute limits.';
      if (!canTrain && canAllocate) {
        reason = `Weights fit (~${weightMB.toFixed(0)} MB), but full AdamW training states (~${reqMB.toFixed(0)} MB) exceed safe browser heap budget (~${safeBudgetMB.toFixed(0)} MB). Use Hybrid PyTorch training or skill-heads-only fine-tuning.`;
      } else if (!canAllocate) {
        reason = `Requires ~${reqMB.toFixed(0)} MB for training (~${weightMB.toFixed(0)} MB weights), exceeding safe device budget (~${safeBudgetMB.toFixed(0)} MB).`;
      }
      return { canAllocate, canTrain, requiredMemoryMB: reqMB, reason };
    };

    const report = {
      webGpuAvailable,
      webGpuAdapterInfo,
      maxBufferSizeMB,
      maxStorageBindingMB,
      wasmSimdSupported,
      deviceMemoryGB,
      hardwareConcurrency,
      indexedDbAvailable,
      storageQuotaMB,
      storageUsageMB,
      safeBudgetMB: Math.round(safeBudgetMB),
      activeComputeBackend: webGpuAvailable ? 'webgpu-hybrid' : 'cpu-typedarray',
      feasibility: {
        small: evaluatePreset('small'),
        medium: evaluatePreset('medium'),
        large: evaluatePreset('large'),
        xl: evaluatePreset('xl'),
      },
    };
    this.cachedReport = report;
    return report;
  }

  getCachedReport() {
    return this.cachedReport;
  }

  async checkWasmSimd() {
    if (typeof WebAssembly !== 'object' || typeof WebAssembly.validate !== 'function') return false;
    try {
      const probe = new Uint8Array([
        0, 97, 115, 109, 1, 0, 0, 0, 1, 5, 1, 96, 0, 1, 123, 3, 2, 1, 0, 10, 10, 1, 8, 0, 65, 0, 253, 15, 253, 98, 11,
      ]);
      return WebAssembly.validate(probe);
    } catch {
      return false;
    }
  }
}

export const hardwareProbe = new HardwareProbe();

// ---- Fast TypedArray Matmul Kernels ----
export function matmulAB(A, B, C, M, K, N, accumulate = false) {
  if (!accumulate) C.fill(0);
  for (let i = 0; i < M; i++) {
    const aRow = i * K;
    const cRow = i * N;
    for (let k = 0; k < K; k++) {
      const aVal = A[aRow + k];
      if (aVal === 0) continue;
      const bRow = k * N;
      let j = 0;
      const limit = N - 3;
      for (; j < limit; j += 4) {
        C[cRow + j] += aVal * B[bRow + j];
        C[cRow + j + 1] += aVal * B[bRow + j + 1];
        C[cRow + j + 2] += aVal * B[bRow + j + 2];
        C[cRow + j + 3] += aVal * B[bRow + j + 3];
      }
      for (; j < N; j++) {
        C[cRow + j] += aVal * B[bRow + j];
      }
    }
  }
}

export function matmulABT(A, B, C, M, K, N, accumulate = false) {
  const limit = K - 3;
  for (let i = 0; i < M; i++) {
    const aRow = i * K;
    const cRow = i * N;
    for (let j = 0; j < N; j++) {
      const bRow = j * K;
      let sum = 0;
      let k = 0;
      for (; k < limit; k += 4) {
        sum +=
          A[aRow + k] * B[bRow + k] +
          A[aRow + k + 1] * B[bRow + k + 1] +
          A[aRow + k + 2] * B[bRow + k + 2] +
          A[aRow + k + 3] * B[bRow + k + 3];
      }
      for (; k < K; k++) sum += A[aRow + k] * B[bRow + k];
      if (accumulate) C[cRow + j] += sum;
      else C[cRow + j] = sum;
    }
  }
}

export function matmulATB(A, B, C, M, K, N, accumulate = false) {
  if (!accumulate) C.fill(0);
  const limit = N - 3;
  for (let k = 0; k < K; k++) {
    const aRow = k * M;
    const bRow = k * N;
    for (let i = 0; i < M; i++) {
      const aVal = A[aRow + i];
      if (aVal === 0) continue;
      const cRow = i * N;
      let j = 0;
      for (; j < limit; j += 4) {
        C[cRow + j] += aVal * B[bRow + j];
        C[cRow + j + 1] += aVal * B[bRow + j + 1];
        C[cRow + j + 2] += aVal * B[bRow + j + 2];
        C[cRow + j + 3] += aVal * B[bRow + j + 3];
      }
      for (; j < N; j++) C[cRow + j] += aVal * B[bRow + j];
    }
  }
}

// ---- Deterministic RNG & Autograd Tensor ----
export class SeededRNG {
  constructor(seed = 1337) {
    this.state = seed >>> 0;
    if (this.state === 0) this.state = 1;
  }
  getState() {
    return this.state >>> 0;
  }
  setState(state) {
    this.state = (state >>> 0) || 1;
  }
  next() {
    let x = this.state;
    x ^= x << 13;
    x ^= x >>> 17;
    x ^= x << 5;
    this.state = x >>> 0;
    return this.state / 4294967296;
  }
  normal(mean = 0, std = 1) {
    const u1 = Math.max(1e-7, this.next());
    const u2 = this.next();
    const z0 = Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
    return mean + std * z0;
  }
}

export class Tensor {
  constructor(shape, opts = {}) {
    const total = shape.reduce((acc, d) => acc * d, 1);
    this.shape = [...shape];
    this.data = opts.data ?? new Float32Array(total);
    this.requiresGrad = opts.requiresGrad ?? false;
    this.frozen = opts.frozen ?? false;
    this.grad = this.requiresGrad ? new Float32Array(total) : new Float32Array(0);
    this.name = opts.name ?? 'tensor';
    this.module = opts.module ?? 'core';
  }
  get size() {
    return this.data.length;
  }
  zeroGrad() {
    if (this.requiresGrad) this.grad.fill(0);
  }
  static zeros(shape, requiresGrad = false, name = 'zeros', module = 'core') {
    return new Tensor(shape, { requiresGrad, name, module });
  }
  static ones(shape, requiresGrad = false, name = 'ones', module = 'core') {
    const t = new Tensor(shape, { requiresGrad, name, module });
    t.data.fill(1);
    return t;
  }
  static randn(shape, std, rng, requiresGrad = true, name = 'param', module = 'core') {
    const t = new Tensor(shape, { requiresGrad, name, module });
    for (let i = 0; i < t.data.length; i++) t.data[i] = rng.normal(0, std);
    return t;
  }
}

export class AutogradTape {
  constructor(enabled = true) {
    this.entries = [];
    this.enabled = enabled;
  }
  record(backward) {
    if (this.enabled) this.entries.push({ backward });
  }
  backward(lossTensor) {
    if (lossTensor.requiresGrad) lossTensor.grad.fill(1);
    for (let i = this.entries.length - 1; i >= 0; i--) {
      this.entries[i].backward();
    }
    this.entries.length = 0;
  }
  clear() {
    this.entries.length = 0;
  }
  matmul(A, B) {
    const [M, K] = A.shape;
    const [BK, N] = B.shape;
    if (K !== BK) throw new Error(`matmul shape mismatch: [${M},${K}] x [${BK},${N}]`);
    const aGrad = A.requiresGrad && !A.frozen;
    const bGrad = B.requiresGrad && !B.frozen;
    const req = this.enabled && (aGrad || bGrad);
    const out = new Tensor([M, N], { requiresGrad: req, name: 'matmul' });
    matmulAB(A.data, B.data, out.data, M, K, N, false);
    if (req) {
      this.record(() => {
        if (aGrad) matmulABT(out.grad, B.data, A.grad, M, N, K, true);
        if (bGrad) matmulATB(A.data, out.grad, B.grad, K, M, N, true);
      });
    }
    return out;
  }
  matmulNT(A, B, rowsOverride) {
    const [M, K] = A.shape;
    const N = rowsOverride ?? B.shape[0];
    const BK = B.shape[1];
    if (K !== BK) throw new Error(`matmulNT shape mismatch: [${M},${K}] x [${N},${BK}]^T`);
    const aGrad = A.requiresGrad && !A.frozen;
    const bGrad = B.requiresGrad && !B.frozen;
    const req = this.enabled && (aGrad || bGrad);
    const out = new Tensor([M, N], { requiresGrad: req, name: 'matmulNT' });
    matmulABT(A.data, B.data, out.data, M, K, N, false);
    if (req) {
      this.record(() => {
        if (aGrad) matmulAB(out.grad, B.data, A.grad, M, N, K, true);
        if (bGrad) matmulATB(out.grad, A.data, B.grad, N, M, K, true);
      });
    }
    return out;
  }
  linear(X, W, b) {
    const out = this.matmul(X, W);
    return b ? this.addBias(out, b) : out;
  }
  addBias(X, b) {
    const [M, N] = X.shape;
    const xGrad = X.requiresGrad && !X.frozen;
    const bGrad = b.requiresGrad && !b.frozen;
    const req = this.enabled && (xGrad || bGrad);
    const out = new Tensor([M, N], { requiresGrad: req, name: 'addBias' });
    for (let i = 0; i < M; i++) {
      const row = i * N;
      for (let j = 0; j < N; j++) out.data[row + j] = X.data[row + j] + b.data[j];
    }
    if (req) {
      this.record(() => {
        if (xGrad) {
          for (let i = 0; i < out.data.length; i++) X.grad[i] += out.grad[i];
        }
        if (bGrad) {
          for (let i = 0; i < M; i++) {
            const row = i * N;
            for (let j = 0; j < N; j++) b.grad[j] += out.grad[row + j];
          }
        }
      });
    }
    return out;
  }
  add(A, B) {
    const aGrad = A.requiresGrad && !A.frozen;
    const bGrad = B.requiresGrad && !B.frozen;
    const req = this.enabled && (aGrad || bGrad);
    const out = new Tensor(A.shape, { requiresGrad: req, name: 'add' });
    for (let i = 0; i < out.data.length; i++) out.data[i] = A.data[i] + B.data[i];
    if (req) {
      this.record(() => {
        if (aGrad) for (let i = 0; i < A.grad.length; i++) A.grad[i] += out.grad[i];
        if (bGrad) for (let i = 0; i < B.grad.length; i++) B.grad[i] += out.grad[i];
      });
    }
    return out;
  }
  mul(A, B) {
    const aGrad = A.requiresGrad && !A.frozen;
    const bGrad = B.requiresGrad && !B.frozen;
    const req = this.enabled && (aGrad || bGrad);
    const out = new Tensor(A.shape, { requiresGrad: req, name: 'mul' });
    for (let i = 0; i < out.data.length; i++) out.data[i] = A.data[i] * B.data[i];
    if (req) {
      this.record(() => {
        if (aGrad) for (let i = 0; i < A.grad.length; i++) A.grad[i] += B.data[i] * out.grad[i];
        if (bGrad) for (let i = 0; i < B.grad.length; i++) B.grad[i] += A.data[i] * out.grad[i];
      });
    }
    return out;
  }
  scale(X, s) {
    const req = this.enabled && X.requiresGrad && !X.frozen;
    const out = new Tensor(X.shape, { requiresGrad: req, name: 'scale' });
    for (let i = 0; i < out.data.length; i++) out.data[i] = X.data[i] * s;
    if (req) {
      this.record(() => {
        for (let i = 0; i < X.grad.length; i++) X.grad[i] += out.grad[i] * s;
      });
    }
    return out;
  }
  gelu(X) {
    const req = this.enabled && X.requiresGrad && !X.frozen;
    const out = new Tensor(X.shape, { requiresGrad: req, name: 'gelu' });
    const c0 = Math.sqrt(2 / Math.PI);
    const n = X.data.length;
    const tanhArr = req ? new Float32Array(n) : null;
    const dArgArr = req ? new Float32Array(n) : null;
    for (let i = 0; i < n; i++) {
      const x = X.data[i];
      const u = c0 * (x + 0.044715 * x * x * x);
      const t = Math.tanh(u);
      out.data[i] = 0.5 * x * (1 + t);
      if (tanhArr && dArgArr) {
        tanhArr[i] = t;
        dArgArr[i] = c0 * (1 + 3 * 0.044715 * x * x);
      }
    }
    if (req && tanhArr && dArgArr) {
      this.record(() => {
        for (let i = 0; i < n; i++) {
          const x = X.data[i];
          const t = tanhArr[i];
          const sech2 = 1 - t * t;
          const dGelu = 0.5 * (1 + t) + 0.5 * x * sech2 * dArgArr[i];
          X.grad[i] += out.grad[i] * dGelu;
        }
      });
    }
    return out;
  }
  sigmoid(X) {
    const req = this.enabled && X.requiresGrad && !X.frozen;
    const out = new Tensor(X.shape, { requiresGrad: req, name: 'sigmoid' });
    for (let i = 0; i < X.data.length; i++) {
      const x = X.data[i];
      out.data[i] = x >= 0 ? 1 / (1 + Math.exp(-x)) : Math.exp(x) / (1 + Math.exp(x));
    }
    if (req) {
      this.record(() => {
        for (let i = 0; i < X.data.length; i++) {
          const y = out.data[i];
          X.grad[i] += out.grad[i] * y * (1 - y);
        }
      });
    }
    return out;
  }
  tanh(X) {
    const req = this.enabled && X.requiresGrad && !X.frozen;
    const out = new Tensor(X.shape, { requiresGrad: req, name: 'tanh' });
    for (let i = 0; i < X.data.length; i++) out.data[i] = Math.tanh(X.data[i]);
    if (req) {
      this.record(() => {
        for (let i = 0; i < X.data.length; i++) {
          const y = out.data[i];
          X.grad[i] += out.grad[i] * (1 - y * y);
        }
      });
    }
    return out;
  }
  layerNorm(X, gamma, beta, eps = 1e-5) {
    const [M, D] = X.shape;
    const xGrad = X.requiresGrad && !X.frozen;
    const gGrad = gamma.requiresGrad && !gamma.frozen;
    const bGrad = beta.requiresGrad && !beta.frozen;
    const req = this.enabled && (xGrad || gGrad || bGrad);
    const out = new Tensor([M, D], { requiresGrad: req, name: 'layerNorm' });
    const xHat = req ? new Float32Array(M * D) : null;
    const invStd = req ? new Float32Array(M) : null;
    for (let i = 0; i < M; i++) {
      const row = i * D;
      let mean = 0;
      for (let j = 0; j < D; j++) mean += X.data[row + j];
      mean /= D;
      let variance = 0;
      for (let j = 0; j < D; j++) {
        const diff = X.data[row + j] - mean;
        variance += diff * diff;
      }
      variance /= D;
      const istd = 1 / Math.sqrt(variance + eps);
      if (invStd) invStd[i] = istd;
      for (let j = 0; j < D; j++) {
        const normVal = (X.data[row + j] - mean) * istd;
        if (xHat) xHat[row + j] = normVal;
        out.data[row + j] = normVal * gamma.data[j] + beta.data[j];
      }
    }
    if (req && xHat && invStd) {
      this.record(() => {
        for (let i = 0; i < M; i++) {
          const row = i * D;
          const istd = invStd[i];
          let sumDyGamma = 0;
          let sumDyGammaXhat = 0;
          for (let j = 0; j < D; j++) {
            const dy = out.grad[row + j];
            const xh = xHat[row + j];
            if (gGrad) gamma.grad[j] += dy * xh;
            if (bGrad) beta.grad[j] += dy;
            const dyg = dy * gamma.data[j];
            sumDyGamma += dyg;
            sumDyGammaXhat += dyg * xh;
          }
          if (xGrad) {
            const invD = 1 / D;
            for (let j = 0; j < D; j++) {
              const dyg = out.grad[row + j] * gamma.data[j];
              X.grad[row + j] += istd * invD * (D * dyg - sumDyGamma - xHat[row + j] * sumDyGammaXhat);
            }
          }
        }
      });
    }
    return out;
  }
  embeddingLookup(table, ids) {
    const seqLen = ids.length;
    const D = table.shape[1];
    const req = this.enabled && table.requiresGrad && !table.frozen;
    const out = new Tensor([seqLen, D], { requiresGrad: req, name: 'embedding' });
    for (let t = 0; t < seqLen; t++) {
      const idx = Math.max(0, Math.min(table.shape[0] - 1, ids[t]));
      const src = idx * D;
      const dst = t * D;
      for (let j = 0; j < D; j++) out.data[dst + j] = table.data[src + j];
    }
    if (req) {
      this.record(() => {
        for (let t = 0; t < seqLen; t++) {
          const idx = Math.max(0, Math.min(table.shape[0] - 1, ids[t]));
          const src = idx * D;
          const dst = t * D;
          for (let j = 0; j < D; j++) table.grad[src + j] += out.grad[dst + j];
        }
      });
    }
    return out;
  }
  meanPool(X) {
    const [M, D] = X.shape;
    const req = this.enabled && X.requiresGrad && !X.frozen;
    const out = new Tensor([1, D], { requiresGrad: req, name: 'meanPool' });
    const scale = 1 / Math.max(1, M);
    for (let i = 0; i < M; i++) {
      const row = i * D;
      for (let j = 0; j < D; j++) out.data[j] += X.data[row + j] * scale;
    }
    if (req) {
      this.record(() => {
        for (let i = 0; i < M; i++) {
          const row = i * D;
          for (let j = 0; j < D; j++) X.grad[row + j] += out.grad[j] * scale;
        }
      });
    }
    return out;
  }
  sliceRow(X, rowIdx) {
    const [, D] = X.shape;
    const req = this.enabled && X.requiresGrad && !X.frozen;
    const out = new Tensor([1, D], { requiresGrad: req, name: 'sliceRow' });
    const base = Math.max(0, Math.min(X.shape[0] - 1, rowIdx)) * D;
    for (let j = 0; j < D; j++) out.data[j] = X.data[base + j];
    if (req) {
      this.record(() => {
        for (let j = 0; j < D; j++) X.grad[base + j] += out.grad[j];
      });
    }
    return out;
  }
  concatCols(tensors) {
    const M = tensors[0].shape[0];
    const totalCols = tensors.reduce((acc, t) => acc + t.shape[1], 0);
    const req = this.enabled && tensors.some((t) => t.requiresGrad && !t.frozen);
    const out = new Tensor([M, totalCols], { requiresGrad: req, name: 'concatCols' });
    for (let i = 0; i < M; i++) {
      let colOffset = 0;
      for (const t of tensors) {
        const w = t.shape[1];
        const src = i * w;
        const dst = i * totalCols + colOffset;
        for (let j = 0; j < w; j++) out.data[dst + j] = t.data[src + j];
        colOffset += w;
      }
    }
    if (req) {
      this.record(() => {
        for (let i = 0; i < M; i++) {
          let colOffset = 0;
          for (const t of tensors) {
            const w = t.shape[1];
            if (t.requiresGrad && !t.frozen) {
              const src = i * w;
              const dst = i * totalCols + colOffset;
              for (let j = 0; j < w; j++) t.grad[src + j] += out.grad[dst + j];
            }
            colOffset += w;
          }
        }
      });
    }
    return out;
  }
  softmax(X) {
    const [M, D] = X.shape;
    const req = this.enabled && X.requiresGrad && !X.frozen;
    const out = new Tensor([M, D], { requiresGrad: req, name: 'softmax' });
    for (let i = 0; i < M; i++) {
      const row = i * D;
      let maxVal = -Infinity;
      for (let j = 0; j < D; j++) if (X.data[row + j] > maxVal) maxVal = X.data[row + j];
      let sum = 0;
      for (let j = 0; j < D; j++) {
        const e = Math.exp(X.data[row + j] - maxVal);
        out.data[row + j] = e;
        sum += e;
      }
      const invSum = 1 / Math.max(1e-12, sum);
      for (let j = 0; j < D; j++) out.data[row + j] *= invSum;
    }
    if (req) {
      this.record(() => {
        for (let i = 0; i < M; i++) {
          const row = i * D;
          let dot = 0;
          for (let j = 0; j < D; j++) dot += out.data[row + j] * out.grad[row + j];
          for (let j = 0; j < D; j++) X.grad[row + j] += out.data[row + j] * (out.grad[row + j] - dot);
        }
      });
    }
    return out;
  }
  l2Normalize(X, eps = 1e-6) {
    const [M, D] = X.shape;
    const req = this.enabled && X.requiresGrad && !X.frozen;
    const out = new Tensor([M, D], { requiresGrad: req, name: 'l2norm' });
    const norms = new Float32Array(M);
    for (let i = 0; i < M; i++) {
      const row = i * D;
      let sq = 0;
      for (let j = 0; j < D; j++) sq += X.data[row + j] * X.data[row + j];
      const norm = Math.sqrt(sq + eps);
      norms[i] = norm;
      const inv = 1 / norm;
      for (let j = 0; j < D; j++) out.data[row + j] = X.data[row + j] * inv;
    }
    if (req) {
      this.record(() => {
        for (let i = 0; i < M; i++) {
          const row = i * D;
          const inv = 1 / norms[i];
          let dot = 0;
          for (let j = 0; j < D; j++) dot += out.data[row + j] * out.grad[row + j];
          for (let j = 0; j < D; j++) X.grad[row + j] += (out.grad[row + j] - out.data[row + j] * dot) * inv;
        }
      });
    }
    return out;
  }
  multiHeadAttention(Q, K, V, nHeads, causal = true) {
    const [T, D] = Q.shape;
    const dHead = Math.floor(D / nHeads);
    const scale = 1 / Math.sqrt(dHead);
    const qGrad = Q.requiresGrad && !Q.frozen;
    const kGrad = K.requiresGrad && !K.frozen;
    const vGrad = V.requiresGrad && !V.frozen;
    const req = this.enabled && (qGrad || kGrad || vGrad);
    const out = new Tensor([T, D], { requiresGrad: req, name: 'mha' });
    const probs = new Float32Array(nHeads * T * T);

    for (let h = 0; h < nHeads; h++) {
      const hOffset = h * dHead;
      const pOffset = h * T * T;
      for (let i = 0; i < T; i++) {
        const qRow = i * D + hOffset;
        const maxAttend = causal ? i : T - 1;
        let maxScore = -Infinity;
        for (let j = 0; j <= maxAttend; j++) {
          const kRow = j * D + hOffset;
          let dot = 0;
          for (let k = 0; k < dHead; k++) dot += Q.data[qRow + k] * K.data[kRow + k];
          const score = dot * scale;
          probs[pOffset + i * T + j] = score;
          if (score > maxScore) maxScore = score;
        }
        let sumExp = 0;
        for (let j = 0; j <= maxAttend; j++) {
          const p = Math.exp(probs[pOffset + i * T + j] - maxScore);
          probs[pOffset + i * T + j] = p;
          sumExp += p;
        }
        const invSum = 1 / Math.max(1e-12, sumExp);
        for (let j = 0; j <= maxAttend; j++) probs[pOffset + i * T + j] *= invSum;
        const oRow = i * D + hOffset;
        for (let j = 0; j <= maxAttend; j++) {
          const attn = probs[pOffset + i * T + j];
          const vRow = j * D + hOffset;
          for (let k = 0; k < dHead; k++) out.data[oRow + k] += attn * V.data[vRow + k];
        }
      }
    }

    if (req) {
      this.record(() => {
        for (let h = 0; h < nHeads; h++) {
          const hOffset = h * dHead;
          const pOffset = h * T * T;
          for (let i = 0; i < T; i++) {
            const oRow = i * D + hOffset;
            const qRow = i * D + hOffset;
            const maxAttend = causal ? i : T - 1;
            const dProbs = new Float32Array(maxAttend + 1);
            let sumAttnDp = 0;
            for (let j = 0; j <= maxAttend; j++) {
              const attn = probs[pOffset + i * T + j];
              const vRow = j * D + hOffset;
              let dp = 0;
              for (let k = 0; k < dHead; k++) {
                const dOut = out.grad[oRow + k];
                dp += dOut * V.data[vRow + k];
                if (vGrad) V.grad[vRow + k] += attn * dOut;
              }
              dProbs[j] = dp;
              sumAttnDp += attn * dp;
            }
            for (let j = 0; j <= maxAttend; j++) {
              const dScore = probs[pOffset + i * T + j] * (dProbs[j] - sumAttnDp) * scale;
              const kRow = j * D + hOffset;
              for (let k = 0; k < dHead; k++) {
                if (qGrad) Q.grad[qRow + k] += dScore * K.data[kRow + k];
                if (kGrad) K.grad[kRow + k] += dScore * Q.data[qRow + k];
              }
            }
          }
        }
      });
    }
    return out;
  }
  crossEntropyLoss(logits, targets) {
    const [M, C] = logits.shape;
    const req = this.enabled && logits.requiresGrad && !logits.frozen;
    const out = new Tensor([1, 1], { requiresGrad: req, name: 'ceLoss' });
    const softmaxProbs = req ? new Float32Array(M * C) : null;
    let totalLoss = 0;
    let validCount = 0;

    for (let i = 0; i < M; i++) {
      const target = targets[i];
      if (target < 0 || target >= C) continue;
      validCount++;
      const row = i * C;
      let maxVal = -Infinity;
      for (let j = 0; j < C; j++) if (logits.data[row + j] > maxVal) maxVal = logits.data[row + j];
      let sum = 0;
      for (let j = 0; j < C; j++) {
        const e = Math.exp(logits.data[row + j] - maxVal);
        if (softmaxProbs) softmaxProbs[row + j] = e;
        sum += e;
      }
      const nll = -(logits.data[row + target] - maxVal - Math.log(Math.max(1e-12, sum)));
      totalLoss += nll;
      if (softmaxProbs) {
        const invSum = 1 / Math.max(1e-12, sum);
        for (let j = 0; j < C; j++) softmaxProbs[row + j] *= invSum;
      }
    }

    const denom = Math.max(1, validCount);
    out.data[0] = totalLoss / denom;
    if (req && softmaxProbs && validCount > 0) {
      this.record(() => {
        const gradScale = out.grad[0] / denom;
        for (let i = 0; i < M; i++) {
          const target = targets[i];
          if (target < 0 || target >= C) continue;
          const row = i * C;
          for (let j = 0; j < C; j++) {
            const indicator = j === target ? 1 : 0;
            logits.grad[row + j] += (softmaxProbs[row + j] - indicator) * gradScale;
          }
        }
      });
    }
    return out;
  }
  cosineTargetLoss(a, b, targetCos) {
    const D = a.shape[1];
    const aGrad = a.requiresGrad && !a.frozen;
    const bGrad = b.requiresGrad && !b.frozen;
    const req = this.enabled && (aGrad || bGrad);
    const out = new Tensor([1, 1], { requiresGrad: req, name: 'cosLoss' });
    let dot = 0;
    for (let j = 0; j < D; j++) dot += a.data[j] * b.data[j];
    const diff = dot - targetCos;
    out.data[0] = diff * diff;
    if (req) {
      this.record(() => {
        const scale = 2 * diff * out.grad[0];
        for (let j = 0; j < D; j++) {
          if (aGrad) a.grad[j] += scale * b.data[j];
          if (bGrad) b.grad[j] += scale * a.data[j];
        }
      });
    }
    return out;
  }
  binaryCrossEntropy(probTensor, target) {
    const req = this.enabled && probTensor.requiresGrad && !probTensor.frozen;
    const out = new Tensor([1, 1], { requiresGrad: req, name: 'bceLoss' });
    const p = Math.max(1e-6, Math.min(1 - 1e-6, probTensor.data[0]));
    out.data[0] = -(target * Math.log(p) + (1 - target) * Math.log(1 - p));
    if (req) {
      this.record(() => {
        const dP = -(target / p - (1 - target) / (1 - p));
        probTensor.grad[0] += dP * out.grad[0];
      });
    }
    return out;
  }
  mseLoss(predTensor, targetArray) {
    const n = Math.min(predTensor.data.length, targetArray.length);
    const req = this.enabled && predTensor.requiresGrad && !predTensor.frozen;
    const out = new Tensor([1, 1], { requiresGrad: req, name: 'mseLoss' });
    let sum = 0;
    for (let i = 0; i < n; i++) {
      const d = predTensor.data[i] - targetArray[i];
      sum += d * d;
    }
    const denom = Math.max(1, n);
    out.data[0] = sum / denom;
    if (req && n > 0) {
      this.record(() => {
        const s = (2 * out.grad[0]) / denom;
        for (let i = 0; i < n; i++) {
          predTensor.grad[i] += s * (predTensor.data[i] - targetArray[i]);
        }
      });
    }
    return out;
  }
  weightedSum(items) {
    const req = this.enabled && items.some((x) => x.tensor.requiresGrad && !x.tensor.frozen);
    const out = new Tensor([1, 1], { requiresGrad: req, name: 'totalLoss' });
    let total = 0;
    for (const item of items) total += item.tensor.data[0] * item.weight;
    out.data[0] = total;
    if (req) {
      this.record(() => {
        for (const item of items) {
          if (item.tensor.requiresGrad && !item.tensor.frozen) {
            item.tensor.grad[0] += out.grad[0] * item.weight;
          }
        }
      });
    }
    return out;
  }
}

export function softmaxArray(arr, len = arr.length) {
  const out = new Float32Array(len);
  let maxVal = -Infinity;
  for (let i = 0; i < len; i++) if (arr[i] > maxVal) maxVal = arr[i];
  let sum = 0;
  for (let i = 0; i < len; i++) {
    const e = Math.exp(arr[i] - maxVal);
    out[i] = e;
    sum += e;
  }
  const inv = 1 / Math.max(1e-12, sum);
  for (let i = 0; i < len; i++) out[i] *= inv;
  return out;
}

export function cosineSimilarity(a, b) {
  let dot = 0, na = 0, nb = 0;
  const n = Math.min(a.length, b.length);
  for (let i = 0; i < n; i++) {
    dot += a[i] * b[i];
    na += a[i] * a[i];
    nb += b[i] * b[i];
  }
  return dot / (Math.sqrt(na * nb) + 1e-8);
}

export function clipGradNorm(params, maxNorm) {
  let sqSum = 0;
  for (const p of params) {
    if (!p.requiresGrad || p.frozen) continue;
    for (let i = 0; i < p.grad.length; i++) sqSum += p.grad[i] * p.grad[i];
  }
  const norm = Math.sqrt(sqSum);
  if (maxNorm > 0 && norm > maxNorm) {
    const scale = maxNorm / (norm + 1e-6);
    for (const p of params) {
      if (!p.requiresGrad || p.frozen) continue;
      for (let i = 0; i < p.grad.length; i++) p.grad[i] *= scale;
    }
  }
  return norm;
}

export class AdamWOptimizer {
  constructor(params) {
    this.stepCount = 0;
    this.m = [];
    this.v = [];
    this.params = params.filter((p) => p.requiresGrad);
    this.m = this.params.map((p) => new Float32Array(p.size));
    this.v = this.params.map((p) => new Float32Array(p.size));
  }
  rebindParameters(params) {
    const nextParams = params.filter((p) => p.requiresGrad);
    const prevMap = new Map();
    for (let i = 0; i < this.params.length; i++) {
      prevMap.set(this.params[i], { m: this.m[i], v: this.v[i] });
    }
    this.params = nextParams;
    this.m = nextParams.map((p) => {
      const prev = prevMap.get(p);
      if (prev && prev.m.length === p.size) return prev.m;
      const arr = new Float32Array(p.size);
      if (prev) arr.set(prev.m.subarray(0, Math.min(prev.m.length, p.size)));
      return arr;
    });
    this.v = nextParams.map((p) => {
      const prev = prevMap.get(p);
      if (prev && prev.v.length === p.size) return prev.v;
      const arr = new Float32Array(p.size);
      if (prev) arr.set(prev.v.subarray(0, Math.min(prev.v.length, p.size)));
      return arr;
    });
  }
  zeroGrad() {
    for (const p of this.params) p.zeroGrad();
  }
  getScheduledLR(peakLR, minLR, warmupSteps, totalSteps) {
    const step = this.stepCount + 1;
    if (warmupSteps > 0 && step <= warmupSteps) return peakLR * (step / warmupSteps);
    const progress = Math.min(1, Math.max(0, (step - warmupSteps) / Math.max(1, totalSteps - warmupSteps)));
    return minLR + 0.5 * (peakLR - minLR) * (1 + Math.cos(Math.PI * progress));
  }
  step(lr, weightDecay = 0.01, beta1 = 0.9, beta2 = 0.999, eps = 1e-8, lrScaleByModule = null) {
    this.stepCount += 1;
    const bc1 = 1 - Math.pow(beta1, this.stepCount);
    const bc2 = 1 - Math.pow(beta2, this.stepCount);
    const oneMinusB1 = 1 - beta1;
    const oneMinusB2 = 1 - beta2;

    for (let idx = 0; idx < this.params.length; idx++) {
      const p = this.params[idx];
      if (p.frozen) continue;
      const effLR = lrScaleByModule && lrScaleByModule[p.module] !== undefined ? lr * lrScaleByModule[p.module] : lr;
      if (effLR <= 0) continue;
      const data = p.data;
      const grad = p.grad;
      const m = this.m[idx];
      const v = this.v[idx];
      const wd = p.shape.length > 1 ? weightDecay : 0;

      for (let i = 0; i < data.length; i++) {
        const g = grad[i];
        if (g === 0 && wd === 0) continue;
        const mNew = beta1 * m[i] + oneMinusB1 * g;
        const vNew = beta2 * v[i] + oneMinusB2 * g * g;
        m[i] = mNew;
        v[i] = vNew;
        const mHat = mNew / bc1;
        const vHat = vNew / bc2;
        if (wd > 0) data[i] -= effLR * wd * data[i];
        data[i] -= (effLR * mHat) / (Math.sqrt(vHat) + eps);
      }
    }
  }
  exportMoments() {
    return {
      stepCount: this.stepCount,
      paramNames: this.params.map((p) => p.name),
      m: this.m.map((arr) => new Float32Array(arr)),
      v: this.v.map((arr) => new Float32Array(arr)),
    };
  }
  importMoments(state) {
    if (!state) return;
    this.stepCount = state.stepCount ?? 0;
    const nameMap = new Map();
    if (Array.isArray(state.paramNames)) {
      state.paramNames.forEach((n, idx) => {
        nameMap.set(n, { m: state.m[idx], v: state.v[idx] });
      });
    }
    for (let i = 0; i < this.params.length; i++) {
      const p = this.params[i];
      const saved = nameMap.get(p.name) ?? (i < (state.m?.length ?? 0) ? { m: state.m[i], v: state.v[i] } : null);
      if (!saved) continue;
      if (saved.m && saved.m.length === this.m[i].length) this.m[i].set(saved.m);
      if (saved.v && saved.v.length === this.v[i].length) this.v[i].set(saved.v);
    }
  }
}

// ---- Bilingual EN/FA Subword Tokenizer ----
export const SPECIAL_TOKENS = {
  PAD: '<pad>',
  UNK: '<unk>',
  BOS: '<bos>',
  EOS: '<eos>',
  MASK: '<mask>',
  SEP: '<sep>',
  EN: '<en>',
  FA: '<fa>',
  ZWNJ: '<zwnj>',
};

export const SPECIAL_IDS = {
  PAD: 0,
  UNK: 1,
  BOS: 2,
  EOS: 3,
  MASK: 4,
  SEP: 5,
  EN: 6,
  FA: 7,
  ZWNJ: 8,
};

const PERSIAN_RANGE_RE = /[\u0600-\u06FF\u0750-\u077F\uFB50-\uFDFF\uFE70-\uFEFF]/;

export class BilingualTokenizer {
  constructor(vocabCapacity = 2048) {
    this.idToToken = [];
    this.tokenToId = new Map();
    this.merges = [];
    this.mergeRanks = new Map();
    this.vocabCapacity = vocabCapacity;
    this.version = TOKENIZER_VERSION;
    this.initBaseInventory();
  }

  initBaseInventory() {
    const specials = [
      SPECIAL_TOKENS.PAD,
      SPECIAL_TOKENS.UNK,
      SPECIAL_TOKENS.BOS,
      SPECIAL_TOKENS.EOS,
      SPECIAL_TOKENS.MASK,
      SPECIAL_TOKENS.SEP,
      SPECIAL_TOKENS.EN,
      SPECIAL_TOKENS.FA,
      SPECIAL_TOKENS.ZWNJ,
    ];
    for (const sp of specials) this.addTokenInternal(sp);

    const asciiChars = `abcdefghijklmnopqrstuvwxyz0123456789.,!?;:'"()-_/+*=@#%&$<>{}[]\\|^~ `;
    for (const ch of asciiChars) {
      this.addTokenInternal(ch);
      this.addTokenInternal(`\u2581${ch}`);
    }

    const faChars =
      'ابپتثجچحخدذرزژسشصضطظعغفقکگلمنوهیآأإؤئءًٌٍَُِّْ،؛؟«»۰۱۲۳۴۵۶۷۸۹';
    for (const ch of faChars) {
      this.addTokenInternal(ch);
      this.addTokenInternal(`\u2581${ch}`);
    }
  }

  addTokenInternal(token) {
    const existing = this.tokenToId.get(token);
    if (existing !== undefined) return existing;
    if (this.idToToken.length >= this.vocabCapacity) return SPECIAL_IDS.UNK;
    const id = this.idToToken.length;
    this.idToToken.push(token);
    this.tokenToId.set(token, id);
    return id;
  }

  get vocabSize() {
    return this.idToToken.length;
  }
  getVocab() {
    return [...this.idToToken];
  }
  getMerges() {
    return this.merges.map(([a, b]) => [a, b]);
  }
  detectLanguage(text) {
    let fa = 0, en = 0;
    for (const ch of String(text ?? '')) {
      if (PERSIAN_RANGE_RE.test(ch)) fa++;
      else if (/[a-zA-Z]/.test(ch)) en++;
    }
    if (fa > 0 && en > 0) return 'mixed';
    if (fa > 0) return 'fa';
    return 'en';
  }
  normalizeText(text) {
    let s = String(text ?? '').normalize('NFC');
    s = s
      .replace(/ي/g, 'ی')
      .replace(/ك/g, 'ک')
      .replace(/ة/g, 'ه')
      .replace(/ى/g, 'ی')
      .replace(/،/g, ' , ')
      .replace(/؛/g, ' ; ')
      .replace(/؟/g, ' ? ');
    const faDigits = '۰۱۲۳۴۵۶۷۸۹';
    const arDigits = '٠١٢٣٤٥٦٧٨٩';
    for (let i = 0; i < 10; i++) {
      s = s.replaceAll(faDigits[i], String(i)).replaceAll(arDigits[i], String(i));
    }
    s = s.replace(/[A-Z]+/g, (m) => m.toLowerCase());
    s = s.replace(/([.,!?;:()"'{}\[\]])/g, ' $1 ');
    s = s.replace(/\s+/g, ' ').trim();
    return s;
  }
  preTokenize(text) {
    const norm = this.normalizeText(text);
    if (!norm) return [];
    const words = norm.split(' ');
    const out = [];
    for (const w of words) {
      if (!w) continue;
      if (w.includes('\u200C')) {
        const parts = w.split('\u200C').filter(Boolean);
        parts.forEach((p, idx) => {
          out.push(idx === 0 ? `\u2581${p}` : p);
          if (idx < parts.length - 1) out.push(SPECIAL_TOKENS.ZWNJ);
        });
      } else {
        out.push(`\u2581${w}`);
      }
    }
    return out;
  }
  wordToInitialSymbols(word) {
    if (word === SPECIAL_TOKENS.ZWNJ) return [SPECIAL_TOKENS.ZWNJ];
    if (word.startsWith('\u2581') && word.length > 1) {
      const chars = Array.from(word.slice(1));
      return [`\u2581${chars[0]}`, ...chars.slice(1)];
    }
    return Array.from(word);
  }
  applyBpeToWord(word) {
    if (word === SPECIAL_TOKENS.ZWNJ) return [SPECIAL_TOKENS.ZWNJ];
    if (this.tokenToId.has(word)) return [word];
    let syms = this.wordToInitialSymbols(word);
    if (syms.length <= 1) return syms;
    while (syms.length > 1) {
      let bestIdx = -1;
      let bestRank = Infinity;
      for (let i = 0; i < syms.length - 1; i++) {
        const key = `${syms[i]}\0${syms[i + 1]}`;
        const rank = this.mergeRanks.get(key);
        if (rank !== undefined && rank < bestRank) {
          bestRank = rank;
          bestIdx = i;
        }
      }
      if (bestIdx === -1) break;
      const merged = syms[bestIdx] + syms[bestIdx + 1];
      const next = [];
      for (let i = 0; i < syms.length; i++) {
        if (i === bestIdx) {
          next.push(merged);
          i++;
        } else {
          next.push(syms[i]);
        }
      }
      syms = next;
    }
    return syms;
  }
  fit(corpus, maxMerges = 512) {
    return this.expandVocabulary(corpus, maxMerges);
  }
  expandVocabulary(corpus, maxNewTokens = 256) {
    const added = [];
    const wordFreq = new Map();
    for (const doc of corpus) {
      for (const w of this.preTokenize(doc)) {
        wordFreq.set(w, (wordFreq.get(w) ?? 0) + 1);
      }
    }
    for (const w of wordFreq.keys()) {
      for (const ch of this.wordToInitialSymbols(w)) {
        if (!this.tokenToId.has(ch) && this.idToToken.length < this.vocabCapacity) {
          const id = this.addTokenInternal(ch);
          if (id !== SPECIAL_IDS.UNK) added.push({ tokenId: id, token: ch, constituentIds: [SPECIAL_IDS.UNK] });
        }
      }
    }
    const wordSyms = new Map();
    for (const w of wordFreq.keys()) wordSyms.set(w, this.applyBpeToWord(w));
    let count = 0;
    while (count < maxNewTokens && this.idToToken.length < this.vocabCapacity) {
      const pairCounts = new Map();
      for (const [w, freq] of wordFreq.entries()) {
        const syms = wordSyms.get(w);
        for (let i = 0; i < syms.length - 1; i++) {
          const a = syms[i];
          const b = syms[i + 1];
          if (a === SPECIAL_TOKENS.ZWNJ || b === SPECIAL_TOKENS.ZWNJ) continue;
          const key = `${a}\0${b}`;
          const existing = pairCounts.get(key);
          if (existing) existing.count += freq;
          else pairCounts.set(key, { a, b, count: freq });
        }
      }
      let best = null;
      for (const [key, item] of pairCounts.entries()) {
        if (item.count >= 2 && (!best || item.count > best.count)) best = { key, ...item };
      }
      if (!best) break;
      const merged = best.a + best.b;
      const idA = this.tokenToId.get(best.a) ?? SPECIAL_IDS.UNK;
      const idB = this.tokenToId.get(best.b) ?? SPECIAL_IDS.UNK;
      this.mergeRanks.set(best.key, this.merges.length);
      this.merges.push([best.a, best.b]);
      if (!this.tokenToId.has(merged)) {
        const newId = this.addTokenInternal(merged);
        if (newId === SPECIAL_IDS.UNK) break;
        added.push({ tokenId: newId, token: merged, constituentIds: [idA, idB] });
        count++;
      }
      for (const [w, syms] of wordSyms.entries()) {
        if (syms.length < 2) continue;
        const next = [];
        for (let i = 0; i < syms.length; i++) {
          if (i < syms.length - 1 && syms[i] === best.a && syms[i + 1] === best.b) {
            next.push(merged);
            i++;
          } else {
            next.push(syms[i]);
          }
        }
        wordSyms.set(w, next);
      }
    }
    return added;
  }
  encode(text, opts = {}) {
    const { addBos = true, addEos = true, addLangTag = true, maxLen = 128 } = opts;
    const ids = [];
    if (addBos) ids.push(SPECIAL_IDS.BOS);
    if (addLangTag) {
      const lang = this.detectLanguage(text);
      ids.push(lang === 'fa' ? SPECIAL_IDS.FA : SPECIAL_IDS.EN);
    }
    const cap = addEos ? maxLen - 1 : maxLen;
    for (const word of this.preTokenize(text)) {
      for (const piece of this.applyBpeToWord(word)) {
        const id = this.tokenToId.get(piece);
        if (id !== undefined) {
          ids.push(id);
        } else {
          for (const ch of Array.from(piece)) {
            ids.push(this.tokenToId.get(ch) ?? SPECIAL_IDS.UNK);
            if (ids.length >= cap) break;
          }
        }
        if (ids.length >= cap) break;
      }
      if (ids.length >= cap) break;
    }
    if (addEos && ids.length < maxLen) ids.push(SPECIAL_IDS.EOS);
    return ids;
  }
  countTokens(text, opts = {}) {
    return this.encode(text, { addBos: false, addEos: false, addLangTag: false, maxLen: 100000, ...opts }).length;
  }
  decode(ids, skipSpecial = true) {
    const pieces = [];
    for (const id of ids) {
      const tok = this.idToToken[id] ?? SPECIAL_TOKENS.UNK;
      if (skipSpecial && id <= SPECIAL_IDS.FA) continue;
      if (tok === SPECIAL_TOKENS.ZWNJ) pieces.push('\u200C');
      else pieces.push(tok);
    }
    return pieces.join('').replace(/\u2581/g, ' ').trim();
  }
  tokenText(id) {
    return this.idToToken[id] ?? SPECIAL_TOKENS.UNK;
  }
  tokenId(tok) {
    return this.tokenToId.get(tok) ?? SPECIAL_IDS.UNK;
  }
  serialize() {
    return {
      version: this.version,
      vocab: [...this.idToToken],
      merges: this.merges.map(([a, b]) => [a, b]),
      vocabCapacity: this.vocabCapacity,
    };
  }
  static deserialize(data) {
    const tok = new BilingualTokenizer(data.vocabCapacity ?? 2048);
    tok.version = data.version ?? '1.0';
    tok.idToToken = [...data.vocab];
    tok.tokenToId.clear();
    data.vocab.forEach((t, idx) => tok.tokenToId.set(t, idx));
    tok.merges = (data.merges ?? []).map(([a, b]) => [a, b]);
    tok.mergeRanks.clear();
    tok.merges.forEach(([a, b], idx) => tok.mergeRanks.set(`${a}\0${b}`, idx));
    return tok;
  }
}

// ---- Core Neural Modules ----
export class LanguageEncoder {
  constructor(vocabCapacity, maxSeqLen, dModel, activeVocabSize, rng) {
    this.vocabCapacity = vocabCapacity;
    this.maxSeqLen = maxSeqLen;
    this.dModel = dModel;
    this.activeVocabSize = activeVocabSize;
    const std = 1 / Math.sqrt(dModel);
    this.tokenEmbedding = Tensor.randn([vocabCapacity, dModel], std, rng, true, 'tokenEmbedding', 'LanguageEncoder');
    this.posEmbedding = Tensor.randn([maxSeqLen, dModel], std * 0.5, rng, true, 'posEmbedding', 'LanguageEncoder');
    this.langEmbedding = Tensor.randn([3, dModel], std * 0.25, rng, true, 'langEmbedding', 'LanguageEncoder');
    this.lnGamma = Tensor.ones([dModel], true, 'encLnGamma', 'LanguageEncoder');
    this.lnBeta = Tensor.zeros([dModel], true, 'encLnBeta', 'LanguageEncoder');
  }
  forward(tape, tokenIds, langId, addPos = true) {
    const len = Math.min(tokenIds.length, this.maxSeqLen);
    const ids = tokenIds.slice(0, len);
    let x = tape.embeddingLookup(this.tokenEmbedding, ids);
    if (addPos) {
      const posIds = new Array(len);
      const langIds = new Array(len);
      for (let i = 0; i < len; i++) {
        posIds[i] = i;
        langIds[i] = langId;
      }
      x = tape.add(x, tape.embeddingLookup(this.posEmbedding, posIds));
      x = tape.add(x, tape.embeddingLookup(this.langEmbedding, langIds));
    }
    return tape.layerNorm(x, this.lnGamma, this.lnBeta);
  }
  initializeExpandedTokens(added, activeVocabSize) {
    const D = this.dModel;
    for (const item of added) {
      const id = item.tokenId;
      if (id >= this.vocabCapacity) continue;
      const base = id * D;
      const parents = item.constituentIds.filter((c) => c >= 0 && c < id);
      if (parents.length > 0) {
        for (let j = 0; j < D; j++) {
          let sum = 0;
          for (const p of parents) sum += this.tokenEmbedding.data[p * D + j];
          this.tokenEmbedding.data[base + j] = sum / parents.length + Math.sin((id + 1) * (j + 1)) * 0.001;
        }
      }
      this.tokenEmbedding.grad.fill(0, base, base + D);
    }
    this.activeVocabSize = Math.min(this.vocabCapacity, activeVocabSize);
  }
  getTrainableParameters() {
    return [this.tokenEmbedding, this.posEmbedding, this.langEmbedding, this.lnGamma, this.lnBeta];
  }
  getParameterStats() {
    const params = this.getTrainableParameters().reduce((acc, t) => acc + t.size, 0);
    return {
      module: 'LanguageEncoder',
      trainableParams: params,
      allocatedParams: params,
      tiedParams: 0,
      neuronWidth: this.dModel,
      memoryBytes: params * 4,
      description: `Bilingual EN/FA subword embeddings (${this.activeVocabSize}/${this.vocabCapacity} tokens), pos (${this.maxSeqLen} ctx) + lang + LayerNorm`,
    };
  }
}

export class ContextNetwork {
  constructor(dModel, nHeads, nLayers, dFF, rng) {
    this.blocks = [];
    this.dModel = dModel;
    this.nHeads = nHeads;
    this.nLayers = nLayers;
    this.dFF = dFF;
    const std = 1 / Math.sqrt(dModel);
    const outStd = std / Math.sqrt(2 * Math.max(1, nLayers));
    const ffn1Std = 1 / Math.sqrt(dModel);
    const ffn2Std = 1 / Math.sqrt(dFF * 2 * Math.max(1, nLayers));
    for (let l = 0; l < nLayers; l++) {
      const p = `ctxL${l}`;
      this.blocks.push({
        ln1Gamma: Tensor.ones([dModel], true, `${p}_ln1G`, 'ContextNetwork'),
        ln1Beta: Tensor.zeros([dModel], true, `${p}_ln1B`, 'ContextNetwork'),
        wq: Tensor.randn([dModel, dModel], std, rng, true, `${p}_wq`, 'ContextNetwork'),
        bq: Tensor.zeros([dModel], true, `${p}_bq`, 'ContextNetwork'),
        wk: Tensor.randn([dModel, dModel], std, rng, true, `${p}_wk`, 'ContextNetwork'),
        bk: Tensor.zeros([dModel], true, `${p}_bk`, 'ContextNetwork'),
        wv: Tensor.randn([dModel, dModel], std, rng, true, `${p}_wv`, 'ContextNetwork'),
        bv: Tensor.zeros([dModel], true, `${p}_bv`, 'ContextNetwork'),
        wo: Tensor.randn([dModel, dModel], outStd, rng, true, `${p}_wo`, 'ContextNetwork'),
        bo: Tensor.zeros([dModel], true, `${p}_bo`, 'ContextNetwork'),
        ln2Gamma: Tensor.ones([dModel], true, `${p}_ln2G`, 'ContextNetwork'),
        ln2Beta: Tensor.zeros([dModel], true, `${p}_ln2B`, 'ContextNetwork'),
        ffn1W: Tensor.randn([dModel, dFF], ffn1Std, rng, true, `${p}_ffn1W`, 'ContextNetwork'),
        ffn1B: Tensor.zeros([dFF], true, `${p}_ffn1B`, 'ContextNetwork'),
        ffn2W: Tensor.randn([dFF, dModel], ffn2Std, rng, true, `${p}_ffn2W`, 'ContextNetwork'),
        ffn2B: Tensor.zeros([dModel], true, `${p}_ffn2B`, 'ContextNetwork'),
      });
    }
  }
  forward(tape, x, causal = true) {
    let h = x;
    for (const blk of this.blocks) {
      const ln1 = tape.layerNorm(h, blk.ln1Gamma, blk.ln1Beta);
      const q = tape.linear(ln1, blk.wq, blk.bq);
      const k = tape.linear(ln1, blk.wk, blk.bk);
      const v = tape.linear(ln1, blk.wv, blk.bv);
      const attn = tape.multiHeadAttention(q, k, v, this.nHeads, causal);
      const proj = tape.linear(attn, blk.wo, blk.bo);
      h = tape.add(h, proj);
      const ln2 = tape.layerNorm(h, blk.ln2Gamma, blk.ln2Beta);
      const ffn1 = tape.gelu(tape.linear(ln2, blk.ffn1W, blk.ffn1B));
      const ffn2 = tape.linear(ffn1, blk.ffn2W, blk.ffn2B);
      h = tape.add(h, ffn2);
    }
    return h;
  }
  getTrainableParameters() {
    const out = [];
    for (const b of this.blocks) {
      out.push(
        b.ln1Gamma, b.ln1Beta, b.wq, b.bq, b.wk, b.bk, b.wv, b.bv, b.wo, b.bo,
        b.ln2Gamma, b.ln2Beta, b.ffn1W, b.ffn1B, b.ffn2W, b.ffn2B
      );
    }
    return out;
  }
  getParameterStats() {
    const params = this.getTrainableParameters().reduce((acc, t) => acc + t.size, 0);
    return {
      module: 'ContextNetwork',
      trainableParams: params,
      allocatedParams: params,
      tiedParams: 0,
      neuronWidth: this.dModel,
      memoryBytes: params * 4,
      description: `${this.nLayers}-layer Pre-LN Transformer (${this.nHeads} heads, FFN=${this.dFF}) shared context encoder`,
    };
  }
}

export class InternalNeuralMemory {
  constructor(memSlots, dModel, rng) {
    this.shortTermBuffer = [];
    this.maxShortTermItems = 12;
    this.episodicStore = [];
    this.maxEpisodicItems = 256;
    this.memSlots = memSlots;
    this.dModel = dModel;
    const std = 1 / Math.sqrt(dModel);
    this.memKeys = Tensor.randn([memSlots, dModel], std, rng, true, 'memKeys', 'InternalNeuralMemory');
    this.memValues = Tensor.randn([memSlots, dModel], std * 0.5, rng, true, 'memValues', 'InternalNeuralMemory');
    this.queryW = Tensor.randn([dModel, dModel], std, rng, true, 'memQueryW', 'InternalNeuralMemory');
    this.queryB = Tensor.zeros([dModel], true, 'memQueryB', 'InternalNeuralMemory');
  }
  retrieve(tape, state) {
    const q = tape.linear(state, this.queryW, this.queryB);
    const scores = tape.scale(tape.matmulNT(q, this.memKeys), 1 / Math.sqrt(this.dModel));
    const weights = tape.softmax(scores);
    const memVec = tape.matmul(weights, this.memValues);
    let topSlot = 0, topScore = -Infinity;
    for (let i = 0; i < weights.data.length; i++) {
      if (weights.data[i] > topScore) {
        topScore = weights.data[i];
        topSlot = i;
      }
    }
    const retrievals = [{
      slotIndex: topSlot,
      source: 'long_term_parametric',
      similarity: topScore,
      label: `Parametric Slot #${topSlot}`,
    }];
    retrievals.push(...this.queryEpisodic(q.data, 2));
    retrievals.push(...this.queryShortTerm(q.data, 1));
    return { memoryVector: memVec, topSlot, topScore, retrievals };
  }
  pushShortTermContext(text, embedding) {
    this.shortTermBuffer.push({ text, embedding: new Float32Array(embedding), timestamp: Date.now() });
    if (this.shortTermBuffer.length > this.maxShortTermItems) this.shortTermBuffer.shift();
  }
  clearShortTermContext() {
    this.shortTermBuffer.length = 0;
  }
  getShortTermContext() {
    return [...this.shortTermBuffer];
  }
  recordEpisode(id, label, text, embedding, outcome) {
    const idx = this.episodicStore.findIndex((e) => e.id === id);
    const rec = { id, label, text, embedding: new Float32Array(embedding), outcome, timestamp: Date.now() };
    if (idx >= 0) this.episodicStore[idx] = rec;
    else {
      this.episodicStore.push(rec);
      if (this.episodicStore.length > this.maxEpisodicItems) this.episodicStore.shift();
    }
  }
  clearEpisodic() {
    this.episodicStore.length = 0;
  }
  getEpisodicStore() {
    return [...this.episodicStore];
  }
  queryEpisodic(queryVec, topK = 3) {
    if (this.episodicStore.length === 0) return [];
    const scored = this.episodicStore.map((rec, idx) => ({
      slotIndex: idx,
      source: 'episodic',
      similarity: cosineSimilarity(queryVec, rec.embedding),
      label: `${rec.label}: ${rec.text.slice(0, 44)}`,
      outcome: rec.outcome,
    }));
    scored.sort((a, b) => b.similarity - a.similarity);
    return scored.slice(0, topK);
  }
  queryShortTerm(queryVec, topK = 2) {
    if (this.shortTermBuffer.length === 0) return [];
    const scored = this.shortTermBuffer.map((rec, idx) => ({
      slotIndex: idx,
      source: 'short_term',
      similarity: cosineSimilarity(queryVec, rec.embedding),
      label: `Context[-${this.shortTermBuffer.length - idx}]: ${rec.text.slice(0, 40)}`,
    }));
    scored.sort((a, b) => b.similarity - a.similarity);
    return scored.slice(0, topK);
  }
  getTrainableParameters() {
    return [this.memKeys, this.memValues, this.queryW, this.queryB];
  }
  getParameterStats() {
    const params = this.getTrainableParameters().reduce((acc, t) => acc + t.size, 0);
    return {
      module: 'InternalNeuralMemory',
      trainableParams: params,
      allocatedParams: params,
      tiedParams: 0,
      neuronWidth: this.dModel,
      memoryBytes: params * 4,
      description: `${this.memSlots} parametric memory slots + ${this.episodicStore.length} episodic + ${this.shortTermBuffer.length} short-term turns`,
    };
  }
}

export class RecurrentReasoningNetwork {
  constructor(dModel, maxSteps, convergenceEps, rng) {
    this.dModel = dModel;
    this.dHidden = Math.round(dModel * 1.5);
    this.maxSteps = maxSteps;
    this.convergenceEps = convergenceEps;
    const inDim = dModel * 3;
    const inStd = 1 / Math.sqrt(inDim);
    const hStd = 1 / Math.sqrt(this.dHidden);
    const dStd = 1 / Math.sqrt(dModel);

    this.inputLnGamma = Tensor.ones([inDim], true, 'reasonLnG', 'RecurrentReasoningNetwork');
    this.inputLnBeta = Tensor.zeros([inDim], true, 'reasonLnB', 'RecurrentReasoningNetwork');
    this.fW1 = Tensor.randn([inDim, this.dHidden], inStd, rng, true, 'reasonFW1', 'RecurrentReasoningNetwork');
    this.fB1 = Tensor.zeros([this.dHidden], true, 'reasonFB1', 'RecurrentReasoningNetwork');
    this.fW2 = Tensor.randn([this.dHidden, dModel], hStd * 0.5, rng, true, 'reasonFW2', 'RecurrentReasoningNetwork');
    this.fB2 = Tensor.zeros([dModel], true, 'reasonFB2', 'RecurrentReasoningNetwork');
    this.gateW = Tensor.randn([inDim, dModel], inStd * 0.5, rng, true, 'reasonGateW', 'RecurrentReasoningNetwork');
    this.gateB = Tensor.zeros([dModel], true, 'reasonGateB', 'RecurrentReasoningNetwork');
    this.haltW = Tensor.randn([dModel, 1], dStd, rng, true, 'reasonHaltW', 'RecurrentReasoningNetwork');
    this.haltB = Tensor.zeros([1], true, 'reasonHaltB', 'RecurrentReasoningNetwork');
  }
  forward(tape, xState, memory, opts = {}) {
    const allowEarlyStop = opts.allowEarlyStop ?? true;
    const maxStepsOverride = opts.maxSteps ?? this.maxSteps;
    let h = xState;
    const haltProbs = [];
    const trace = [];
    let retrievals = [];

    for (let step = 0; step < maxStepsOverride; step++) {
      let memVec, topSlot = -1, topScore = 0;
      if (memory) {
        const ret = memory.retrieve(tape, h);
        memVec = ret.memoryVector;
        topSlot = ret.topSlot;
        topScore = ret.topScore;
        if (step === 0 || ret.retrievals.length > 0) retrievals = ret.retrievals;
      } else {
        memVec = Tensor.zeros([1, this.dModel], false, 'noMem');
      }
      const concat = tape.concatCols([h, xState, memVec]);
      const norm = tape.layerNorm(concat, this.inputLnGamma, this.inputLnBeta);
      const f1 = tape.gelu(tape.linear(norm, this.fW1, this.fB1));
      const f2 = tape.tanh(tape.linear(f1, this.fW2, this.fB2));
      const gate = tape.sigmoid(tape.linear(norm, this.gateW, this.gateB));
      const delta = tape.mul(gate, f2);
      const nextH = tape.add(h, delta);
      const haltProb = tape.sigmoid(tape.linear(nextH, this.haltW, this.haltB));
      haltProbs.push(haltProb);

      let hNormSq = 0, dNormSq = 0;
      for (let j = 0; j < this.dModel; j++) {
        hNormSq += nextH.data[j] * nextH.data[j];
        dNormSq += delta.data[j] * delta.data[j];
      }
      const stateNorm = Math.sqrt(hNormSq);
      const deltaNorm = Math.sqrt(dNormSq);
      const hp = haltProb.data[0];
      trace.push({ step: step + 1, stateNorm, deltaNorm, haltProb: hp, memoryTopScore: topScore, memoryTopSlot: topSlot });
      h = nextH;
      if (allowEarlyStop && step >= 0 && (hp >= 0.72 || deltaNorm < this.convergenceEps)) break;
    }
    return { finalState: h, haltProbs, trace, memoryRetrievals: retrievals };
  }
  getTrainableParameters() {
    return [
      this.inputLnGamma, this.inputLnBeta,
      this.fW1, this.fB1, this.fW2, this.fB2,
      this.gateW, this.gateB, this.haltW, this.haltB,
    ];
  }
  getParameterStats() {
    const params = this.getTrainableParameters().reduce((acc, t) => acc + t.size, 0);
    return {
      module: 'RecurrentReasoningNetwork',
      trainableParams: params,
      allocatedParams: params,
      tiedParams: 0,
      neuronWidth: this.dHidden,
      memoryBytes: params * 4,
      description: `Iterative refinement h(t+1)=h(t)+g*F(h(t),x,m(t)) up to ${this.maxSteps} steps with halt gate`,
    };
  }
}

// ---- Semantic Network (Preserved & Extended with Multi-Domain Support) ----
export const RELATION_LABELS = [
  'is_a', 'capable_of', 'synonym_of', 'antonym_of', 'part_of',
  'used_for', 'translation_of', 'causes', 'located_at', 'unrelated',
];

export const SEMANTIC_ROLES = [
  'agent', 'action', 'patient', 'attribute', 'location', 'instrument', 'concept', 'context',
];

export const DOMAIN_LABELS = [
  // Original 12 (indices 0..11 preserved for v1.0 checkpoint compatibility)
  'nature_animals', 'science_physics', 'computing_ai', 'daily_life',
  'emotion_cognition', 'spatial_motion', 'finance_institution', 'food_material',
  'time_logic', 'translation_pair', 'negative_contradiction', 'general_concept',
  // Extended v5.5 multi-disciplinary domains (indices 12..21)
  'mathematics', 'astronomy_space', 'programming_software', 'reading_writing',
  'physics', 'chemistry', 'biology', 'engineering', 'data_analysis', 'history_humanities',
];

export class SemanticNetwork {
  constructor(dModel, rng) {
    this.dModel = dModel;
    const std = 1 / Math.sqrt(dModel);
    const pairStd = 1 / Math.sqrt(dModel * 2);
    this.semW1 = Tensor.randn([dModel, dModel], std, rng, true, 'semW1', 'SemanticNetwork');
    this.semB1 = Tensor.zeros([dModel], true, 'semB1', 'SemanticNetwork');
    this.semW2 = Tensor.randn([dModel, dModel], std, rng, true, 'semW2', 'SemanticNetwork');
    this.semB2 = Tensor.zeros([dModel], true, 'semB2', 'SemanticNetwork');
    this.semLnGamma = Tensor.ones([dModel], true, 'semLnG', 'SemanticNetwork');
    this.semLnBeta = Tensor.zeros([dModel], true, 'semLnB', 'SemanticNetwork');
    this.roleHeadW = Tensor.randn([dModel, SEMANTIC_ROLES.length], std, rng, true, 'roleHeadW', 'SemanticNetwork');
    this.roleHeadB = Tensor.zeros([SEMANTIC_ROLES.length], true, 'roleHeadB', 'SemanticNetwork');
    this.relPairW = Tensor.randn([dModel * 2, dModel], pairStd, rng, true, 'relPairW', 'SemanticNetwork');
    this.relPairB = Tensor.zeros([dModel], true, 'relPairB', 'SemanticNetwork');
    this.relOutW = Tensor.randn([dModel, RELATION_LABELS.length], std, rng, true, 'relOutW', 'SemanticNetwork');
    this.relOutB = Tensor.zeros([RELATION_LABELS.length], true, 'relOutB', 'SemanticNetwork');
    this.domainHeadW = Tensor.randn([dModel, DOMAIN_LABELS.length], std, rng, true, 'domainHeadW', 'SemanticNetwork');
    this.domainHeadB = Tensor.zeros([DOMAIN_LABELS.length], true, 'domainHeadB', 'SemanticNetwork');
  }
  forwardSequence(tape, x) {
    const h1 = tape.gelu(tape.linear(x, this.semW1, this.semB1));
    const h2 = tape.linear(h1, this.semW2, this.semB2);
    const tokenSemantics = tape.layerNorm(tape.add(x, h2), this.semLnGamma, this.semLnBeta);
    const sentenceEmbedding = tape.l2Normalize(tape.meanPool(tokenSemantics));
    return { tokenSemantics, sentenceEmbedding };
  }
  predictRoles(tape, tokenSemantics) {
    return tape.linear(tokenSemantics, this.roleHeadW, this.roleHeadB);
  }
  predictDomain(tape, state) {
    return tape.linear(state, this.domainHeadW, this.domainHeadB);
  }
  predictRelation(tape, e1, e2) {
    const pair = tape.concatCols([e1, e2]);
    const h = tape.gelu(tape.linear(pair, this.relPairW, this.relPairB));
    return tape.linear(h, this.relOutW, this.relOutB);
  }
  getTrainableParameters() {
    return [
      this.semW1, this.semB1, this.semW2, this.semB2,
      this.semLnGamma, this.semLnBeta,
      this.roleHeadW, this.roleHeadB,
      this.relPairW, this.relPairB, this.relOutW, this.relOutB,
      this.domainHeadW, this.domainHeadB,
    ];
  }
  getParameterStats() {
    const params = this.getTrainableParameters().reduce((acc, t) => acc + t.size, 0);
    return {
      module: 'SemanticNetwork',
      trainableParams: params,
      allocatedParams: params,
      tiedParams: 0,
      neuronWidth: this.dModel,
      memoryBytes: params * 4,
      description: `Role (${SEMANTIC_ROLES.length}), relation (${RELATION_LABELS.length}), domain (${DOMAIN_LABELS.length}) & contrastive projections`,
    };
  }
}

export class UncertaintyHead {
  constructor(dModel, rng) {
    this.dHidden = 64;
    this.dModel = dModel;
    const std = 1 / Math.sqrt(dModel);
    const hStd = 1 / Math.sqrt(this.dHidden);
    this.confW1 = Tensor.randn([dModel, this.dHidden], std, rng, true, 'confW1', 'UncertaintyHead');
    this.confB1 = Tensor.zeros([this.dHidden], true, 'confB1', 'UncertaintyHead');
    this.confW2 = Tensor.randn([this.dHidden, 1], hStd, rng, true, 'confW2', 'UncertaintyHead');
    this.confB2 = Tensor.zeros([1], true, 'confB2', 'UncertaintyHead');
  }
  forwardConfidence(tape, state) {
    const h = tape.gelu(tape.linear(state, this.confW1, this.confB1));
    return tape.sigmoid(tape.linear(h, this.confW2, this.confB2));
  }
  computeNormalizedEntropy(probs) {
    const n = probs.length;
    if (n <= 1) return 0;
    let ent = 0;
    for (let i = 0; i < n; i++) {
      const p = probs[i];
      if (p > 1e-12) ent -= p * Math.log(p);
    }
    return Math.min(1, Math.max(0, ent / Math.log(n)));
  }
  evaluate({
    nextTokenLogits, activeVocabSize, tokenTextLookup,
    domainLogits, domainLabels,
    relationLogits, relationLabels,
    learnedConfidence, reasoningState, topTokenEmbedding, memoryTopScore,
  }) {
    const tokProbs = softmaxArray(nextTokenLogits, activeVocabSize);
    const domProbs = softmaxArray(domainLogits);
    const relProbs = softmaxArray(relationLogits);
    const tokEnt = this.computeNormalizedEntropy(tokProbs);
    const domEnt = this.computeNormalizedEntropy(domProbs);
    const relEnt = this.computeNormalizedEntropy(relProbs);

    const indexed = [];
    for (let i = 0; i < tokProbs.length; i++) indexed.push({ i, p: tokProbs[i] });
    indexed.sort((a, b) => b.p - a.p);
    const topMargin = (indexed[0]?.p ?? 0) - (indexed[1]?.p ?? 0);

    const semanticConsistency = topTokenEmbedding
      ? Math.max(0, Math.min(1, (cosineSimilarity(reasoningState, topTokenEmbedding) + 1) * 0.5))
      : 0.5;
    const normalizedEntropy = Math.min(1, Math.max(0, 0.5 * tokEnt + 0.3 * domEnt + 0.2 * relEnt));
    const confidence = Math.max(
      0,
      Math.min(1, 0.45 * learnedConfidence + 0.3 * (1 - normalizedEntropy) + 0.15 * semanticConsistency + 0.1 * Math.min(1, memoryTopScore * 4))
    );
    const isUncertain = confidence < 0.48 || normalizedEntropy > 0.72 || topMargin < 0.04;

    const alternatives = [];
    for (let k = 0; k < Math.min(3, indexed.length); k++) {
      alternatives.push({ label: tokenTextLookup(indexed[k].i), probability: indexed[k].p, type: 'next_token' });
    }
    const domSort = Array.from(domProbs).map((p, idx) => ({ idx, p })).sort((a, b) => b.p - a.p);
    for (let k = 0; k < Math.min(2, domSort.length); k++) {
      alternatives.push({ label: domainLabels[domSort[k].idx] ?? 'domain', probability: domSort[k].p, type: 'domain' });
    }
    const relSort = Array.from(relProbs).map((p, idx) => ({ idx, p })).sort((a, b) => b.p - a.p);
    for (let k = 0; k < Math.min(2, relSort.length); k++) {
      alternatives.push({ label: relationLabels[relSort[k].idx] ?? 'relation', probability: relSort[k].p, type: 'relation' });
    }

    let reason = 'Calibrated confidence within normal operating threshold.';
    if (isUncertain) {
      if (normalizedEntropy > 0.72) reason = 'High predictive entropy across token and domain distributions (possible OOD or ambiguous input).';
      else if (topMargin < 0.04) reason = 'Near-tie between competing candidate interpretations (low top-2 probability margin).';
      else reason = 'Low learned confidence score from recurrent verification head.';
    }
    return { confidence, normalizedEntropy, topMargin, semanticConsistency, isUncertain, reason, alternatives };
  }
  getTrainableParameters() {
    return [this.confW1, this.confB1, this.confW2, this.confB2];
  }
  getParameterStats() {
    const params = this.getTrainableParameters().reduce((acc, t) => acc + t.size, 0);
    return {
      module: 'UncertaintyHead',
      trainableParams: params,
      allocatedParams: params,
      tiedParams: 0,
      neuronWidth: this.dHidden,
      memoryBytes: params * 4,
      description: 'Entropy, top-2 margin, and learned confidence calibration head',
    };
  }
}

// ---- v5.5 Universal Skill Registry, Skill Router & Task-Specific Skill Heads ----
export const CORE_SKILL_DEFINITIONS = [
  {
    id: 'language_understanding',
    label: 'Language & Semantics (EN/FA)',
    domain: 'general_concept',
    subLabels: ['semantic_qa', 'entity_relation', 'classification', 'paraphrase_summary', 'ambiguity_resolution', 'instruction_following'],
    supportsTools: false,
    description: 'Bilingual EN/FA sentence comprehension, relations, ambiguity & causal LM.',
  },
  {
    id: 'math_reasoning',
    label: 'Mathematics & Symbolic Logic',
    domain: 'mathematics',
    subLabels: ['arithmetic', 'algebra', 'geometry', 'probability_stats', 'logic_proof', 'error_detection'],
    supportsTools: true,
    description: 'Step-by-step math reasoning, error diagnosis & symbolic/calculator verification.',
  },
  {
    id: 'astronomy_space',
    label: 'Astronomy & Space Sciences',
    domain: 'astronomy_space',
    subLabels: ['solar_system', 'stars_galaxies', 'astrophysics', 'cosmology', 'observational_data', 'epistemic_uncertainty'],
    supportsTools: true,
    description: 'Astrophysics, planetary/orbital calculations, unit checks & observational claims.',
  },
  {
    id: 'programming_software',
    label: 'Programming & Debugging',
    domain: 'programming_software',
    subLabels: ['python', 'javascript', 'html_css', 'algorithms_ds', 'debugging', 'api_complexity'],
    supportsTools: true,
    description: 'Code understanding, bug/syntax detection, JS sandbox verification & complexity.',
  },
  {
    id: 'reading_writing',
    label: 'Reading, Documents & Writing',
    domain: 'reading_writing',
    subLabels: ['key_points', 'summarization', 'document_qa', 'translation_en_fa', 'grammar_style', 'grounded_check'],
    supportsTools: true,
    description: 'Long-context chunked reading, grounded QA, citation & unsupported-claim detection.',
  },
  {
    id: 'general_reasoning',
    label: 'General Multi-Step Reasoning',
    domain: 'time_logic',
    subLabels: ['syllogism', 'conditional', 'transitive_order', 'disjunction', 'causal_chain', 'abstain_unknown'],
    supportsTools: false,
    description: 'Deductive logic chains, multi-step inference & OOD length generalization.',
  },
];

export class SkillHeadModule {
  constructor(skillDef, dModel, rng) {
    this.skillId = skillDef.id;
    this.label = skillDef.label;
    this.domain = skillDef.domain;
    this.subLabels = [...(skillDef.subLabels ?? ['positive', 'negative', 'uncertain'])];
    this.supportsTools = Boolean(skillDef.supportsTools);
    this.description = skillDef.description ?? '';
    this.dModel = dModel;
    this.dHidden = Math.max(32, Math.round(dModel * 0.5));
    const modName = `SkillHead:${this.skillId}`;
    const std1 = 1 / Math.sqrt(dModel);
    const std2 = 1 / Math.sqrt(this.dHidden);

    this.w1 = Tensor.randn([dModel, this.dHidden], std1, rng, true, `skill_${this.skillId}_w1`, modName);
    this.b1 = Tensor.zeros([this.dHidden], true, `skill_${this.skillId}_b1`, modName);
    this.w2 = Tensor.randn([this.dHidden, this.subLabels.length], std2, rng, true, `skill_${this.skillId}_w2`, modName);
    this.b2 = Tensor.zeros([this.subLabels.length], true, `skill_${this.skillId}_b2`, modName);
    // Aux head: [needsToolProb, grounded/validProb, difficultyPred]
    this.auxW = Tensor.randn([this.dHidden, 3], std2, rng, true, `skill_${this.skillId}_auxW`, modName);
    this.auxB = Tensor.zeros([3], true, `skill_${this.skillId}_auxB`, modName);
    // Token-level salience projection for grounded span extraction
    this.salienceW = Tensor.randn([dModel, 1], std1, rng, true, `skill_${this.skillId}_salW`, modName);
    this.salienceB = Tensor.zeros([1], true, `skill_${this.skillId}_salB`, modName);
  }

  forward(tape, reasonedState, tokenStates = null) {
    const hidden = tape.gelu(tape.linear(reasonedState, this.w1, this.b1));
    const subLogits = tape.linear(hidden, this.w2, this.b2);
    const auxProbs = tape.sigmoid(tape.linear(hidden, this.auxW, this.auxB));
    let tokenSalience = null;
    if (tokenStates) {
      tokenSalience = tape.sigmoid(tape.linear(tokenStates, this.salienceW, this.salienceB));
    }
    return { hidden, subLogits, auxProbs, tokenSalience };
  }

  getTrainableParameters() {
    return [this.w1, this.b1, this.w2, this.b2, this.auxW, this.auxB, this.salienceW, this.salienceB];
  }

  getParameterStats() {
    const params = this.getTrainableParameters().reduce((acc, t) => acc + t.size, 0);
    return {
      module: `SkillHead:${this.skillId}`,
      skillId: this.skillId,
      trainableParams: params,
      allocatedParams: params,
      tiedParams: 0,
      neuronWidth: this.dHidden,
      memoryBytes: params * 4,
      description: `${this.label} (${this.subLabels.length} sub-tasks, tools=${this.supportsTools})`,
    };
  }

  serializeMeta() {
    return {
      id: this.skillId,
      label: this.label,
      domain: this.domain,
      subLabels: [...this.subLabels],
      supportsTools: this.supportsTools,
      description: this.description,
    };
  }
}

export class SkillRouter {
  constructor(dModel, skillDefs, rng) {
    this.dModel = dModel;
    this.dHidden = Math.max(32, Math.round(dModel * 0.5));
    this.skills = skillDefs.map((s) => ({ ...s }));
    const std1 = 1 / Math.sqrt(dModel);
    const std2 = 1 / Math.sqrt(this.dHidden);
    this.w1 = Tensor.randn([dModel, this.dHidden], std1, rng, true, 'routerW1', 'SkillRouter');
    this.b1 = Tensor.zeros([this.dHidden], true, 'routerB1', 'SkillRouter');
    this.w2 = Tensor.randn([this.dHidden, this.skills.length], std2, rng, true, 'routerW2', 'SkillRouter');
    this.b2 = Tensor.zeros([this.skills.length], true, 'routerB2', 'SkillRouter');
  }

  forward(tape, state) {
    const h = tape.gelu(tape.linear(state, this.w1, this.b1));
    return tape.linear(h, this.w2, this.b2);
  }

  expandForNewSkill(skillDef, rng) {
    const existingIdx = this.skills.findIndex((s) => s.id === skillDef.id);
    if (existingIdx >= 0) return existingIdx;
    const oldCount = this.skills.length;
    const newCount = oldCount + 1;
    this.skills.push({ ...skillDef });
    const std2 = 1 / Math.sqrt(this.dHidden);
    const newW2 = Tensor.randn([this.dHidden, newCount], std2, rng, true, 'routerW2', 'SkillRouter');
    const newB2 = Tensor.zeros([newCount], true, 'routerB2', 'SkillRouter');
    for (let r = 0; r < this.dHidden; r++) {
      for (let c = 0; c < oldCount; c++) {
        newW2.data[r * newCount + c] = this.w2.data[r * oldCount + c];
      }
    }
    for (let c = 0; c < oldCount; c++) {
      newB2.data[c] = this.b2.data[c];
    }
    this.w2 = newW2;
    this.b2 = newB2;
    return newCount - 1;
  }

  getSkillIndex(skillId) {
    return this.skills.findIndex((s) => s.id === skillId);
  }

  getTrainableParameters() {
    return [this.w1, this.b1, this.w2, this.b2];
  }

  getParameterStats() {
    const params = this.getTrainableParameters().reduce((acc, t) => acc + t.size, 0);
    return {
      module: 'SkillRouter',
      trainableParams: params,
      allocatedParams: params,
      tiedParams: 0,
      neuronWidth: this.dHidden,
      memoryBytes: params * 4,
      description: `Routes inputs across ${this.skills.length} trainable neural skill heads`,
    };
  }
}

// ---- Model Presets ----
export const MODEL_PRESETS = {
  small: {
    preset: 'small',
    dModel: 256,
    nHeads: 4,
    nLayers: 2,
    dFF: 768,
    vocabCapacity: 2048,
    maxSeqLen: 128,
    memSlots: 64,
    reasoningMaxSteps: 4,
    reasoningEps: 0.025,
    tieOutputWeights: true,
  },
  medium: {
    preset: 'medium',
    dModel: 384,
    nHeads: 6,
    nLayers: 6,
    dFF: 1408,
    vocabCapacity: 4096,
    maxSeqLen: 256,
    memSlots: 96,
    reasoningMaxSteps: 4,
    reasoningEps: 0.02,
    tieOutputWeights: true,
  },
  large: {
    preset: 'large',
    dModel: 512,
    nHeads: 8,
    nLayers: 8,
    dFF: 1792,
    vocabCapacity: 6144,
    maxSeqLen: 384,
    memSlots: 128,
    reasoningMaxSteps: 5,
    reasoningEps: 0.02,
    tieOutputWeights: true,
  },
  xl: {
    preset: 'xl',
    dModel: 640,
    nHeads: 8,
    nLayers: 8,
    dFF: 2304,
    vocabCapacity: 8192,
    maxSeqLen: 512,
    memSlots: 160,
    reasoningMaxSteps: 5,
    reasoningEps: 0.02,
    tieOutputWeights: true,
  },
};

export const DEFAULT_ABLATION = {
  useEncoder: true,
  useSemantic: true,
  useContext: true,
  useReasoning: true,
  useMemory: true,
  useSkillHeads: true,
};

export const TRAINING_SCOPES = {
  full: { id: 'full', label: 'Full Model (Core + Skill Heads)', lrScales: null, freezeModules: [] },
  fine_tune: {
    id: 'fine_tune',
    label: 'Fine-Tune (Low-LR Core + Full Skill Heads)',
    lrScales: {
      LanguageEncoder: 0.25,
      ContextNetwork: 0.25,
      SemanticNetwork: 0.35,
      InternalNeuralMemory: 0.5,
      RecurrentReasoningNetwork: 0.5,
      UncertaintyHead: 0.5,
      LanguageHead: 0.25,
    },
    freezeModules: [],
  },
  skill_heads_only: {
    id: 'skill_heads_only',
    label: 'Skill Heads + Router Only (Shared Core Frozen)',
    lrScales: null,
    freezeModules: ['LanguageEncoder', 'ContextNetwork', 'SemanticNetwork', 'InternalNeuralMemory', 'RecurrentReasoningNetwork', 'LanguageHead'],
  },
  shared_core_only: {
    id: 'shared_core_only',
    label: 'Shared Core Only (Skill Heads Frozen)',
    lrScales: null,
    freezeModules: ['SkillHead:*'],
  },
  specific_skill: {
    id: 'specific_skill',
    label: 'Target Skill Head + Router Only',
    lrScales: null,
    freezeModules: ['LanguageEncoder', 'ContextNetwork', 'SemanticNetwork', 'InternalNeuralMemory', 'RecurrentReasoningNetwork', 'LanguageHead', 'SkillHead:OTHER'],
  },
};

// ---- Main NLC v5.5 Neural Model ----
export class NLCModel {
  constructor(preset = 'small', ablation = { ...DEFAULT_ABLATION }, seed = 202604) {
    this.archVersion = NLC_ARCH_VERSION;
    this.seed = seed;
    this.rng = new SeededRNG(seed);
    this.config = { ...MODEL_PRESETS[preset] };
    this.ablation = { ...DEFAULT_ABLATION, ...ablation };
    this.tokenizer = new BilingualTokenizer(this.config.vocabCapacity);

    this.encoder = new LanguageEncoder(
      this.config.vocabCapacity,
      this.config.maxSeqLen,
      this.config.dModel,
      this.tokenizer.vocabSize,
      this.rng
    );
    this.context = new ContextNetwork(
      this.config.dModel,
      this.config.nHeads,
      this.config.nLayers,
      this.config.dFF,
      this.rng
    );
    this.semantic = new SemanticNetwork(this.config.dModel, this.rng);
    this.memory = new InternalNeuralMemory(this.config.memSlots, this.config.dModel, this.rng);
    this.reasoning = new RecurrentReasoningNetwork(
      this.config.dModel,
      this.config.reasoningMaxSteps,
      this.config.reasoningEps,
      this.rng
    );
    this.verifier = new UncertaintyHead(this.config.dModel, this.rng);
    this.outputBias = Tensor.zeros([this.config.vocabCapacity], true, 'outputBias', 'LanguageHead');

    // v5.5 Universal Skill Router & Skill-Specific Neural Heads
    this.skillHeads = new Map();
    for (const def of CORE_SKILL_DEFINITIONS) {
      this.skillHeads.set(def.id, new SkillHeadModule(def, this.config.dModel, this.rng));
    }
    this.skillRouter = new SkillRouter(this.config.dModel, CORE_SKILL_DEFINITIONS, this.rng);
  }

  setAblation(ablation) {
    this.ablation = { ...DEFAULT_ABLATION, ...ablation };
  }

  registerSkill(skillDef) {
    if (!skillDef || !skillDef.id) throw new Error('Skill definition requires an id.');
    if (this.skillHeads.has(skillDef.id)) return this.skillHeads.get(skillDef.id);
    const head = new SkillHeadModule(skillDef, this.config.dModel, this.rng);
    this.skillHeads.set(skillDef.id, head);
    this.skillRouter.expandForNewSkill(skillDef, this.rng);
    return head;
  }

  listSkills() {
    return Array.from(this.skillHeads.values()).map((h) => h.serializeMeta());
  }

  applyTrainingScope(scopeId = 'full', targetSkillId = null) {
    const scope = TRAINING_SCOPES[scopeId] ?? TRAINING_SCOPES.full;
    const all = this.getTrainableParameters(false);
    for (const p of all) p.frozen = false;

    for (const p of all) {
      for (const pattern of scope.freezeModules) {
        if (pattern === p.module) {
          p.frozen = true;
        } else if (pattern === 'SkillHead:*' && p.module.startsWith('SkillHead:')) {
          p.frozen = true;
        } else if (pattern === 'SkillHead:OTHER' && p.module.startsWith('SkillHead:')) {
          if (!targetSkillId || p.module !== `SkillHead:${targetSkillId}`) p.frozen = true;
        }
      }
    }
    return scope;
  }

  getTrainableParameters(activeOnly = false) {
    const params = [];
    if (!activeOnly || this.ablation.useEncoder) params.push(...this.encoder.getTrainableParameters());
    if (!activeOnly || this.ablation.useContext) params.push(...this.context.getTrainableParameters());
    if (!activeOnly || this.ablation.useSemantic) params.push(...this.semantic.getTrainableParameters());
    if (!activeOnly || this.ablation.useMemory) params.push(...this.memory.getTrainableParameters());
    if (!activeOnly || this.ablation.useReasoning) params.push(...this.reasoning.getTrainableParameters());
    params.push(...this.verifier.getTrainableParameters());
    params.push(this.outputBias);
    if (!activeOnly || this.ablation.useSkillHeads !== false) {
      params.push(...this.skillRouter.getTrainableParameters());
      for (const head of this.skillHeads.values()) {
        params.push(...head.getTrainableParameters());
      }
    }
    return params;
  }

  getParameterBreakdown() {
    this.encoder.activeVocabSize = this.tokenizer.vocabSize;
    const modules = [
      this.encoder.getParameterStats(),
      this.context.getParameterStats(),
      this.semantic.getParameterStats(),
      this.memory.getParameterStats(),
      this.reasoning.getParameterStats(),
      this.verifier.getParameterStats(),
      this.skillRouter.getParameterStats(),
      ...Array.from(this.skillHeads.values()).map((h) => h.getParameterStats()),
      {
        module: 'OutputHead (Weight-Tied)',
        trainableParams: this.outputBias.size,
        allocatedParams: this.outputBias.size,
        tiedParams: this.encoder.tokenEmbedding.size,
        neuronWidth: this.tokenizer.vocabSize,
        memoryBytes: this.outputBias.size * 4,
        description: `Shares tokenEmbedding weights (${this.encoder.tokenEmbedding.size.toLocaleString()} tied) + ${this.outputBias.size.toLocaleString()} biases`,
      },
    ];
    const totalAllocatedParams = modules.reduce((acc, m) => acc + m.allocatedParams, 0);
    const totalTrainableParams = modules.reduce((acc, m) => acc + m.trainableParams, 0);
    const activeSet = new Set(this.getTrainableParameters(true));
    let activeTrainableParams = 0;
    let unfrozenTrainableParams = 0;
    for (const p of activeSet) {
      activeTrainableParams += p.size;
      if (!p.frozen) unfrozenTrainableParams += p.size;
    }
    const tiedParams = this.config.tieOutputWeights ? this.encoder.tokenEmbedding.size : 0;
    const neuronDimensionSum = modules.reduce((acc, m) => acc + m.neuronWidth, 0);
    const estimatedWeightMemoryMB = (totalAllocatedParams * 4) / (1024 * 1024);
    const estimatedTrainingMemoryMB = (totalAllocatedParams * 16) / (1024 * 1024);
    return {
      preset: this.config.preset,
      archVersion: this.archVersion,
      totalAllocatedParams,
      totalTrainableParams,
      activeTrainableParams,
      unfrozenTrainableParams,
      tiedParams,
      neuronDimensionSum,
      estimatedWeightMemoryMB,
      estimatedTrainingMemoryMB,
      modules,
    };
  }

  expandVocabularyFromCorpus(corpus, maxNewTokens = 256) {
    const added = this.tokenizer.expandVocabulary(corpus, maxNewTokens);
    this.encoder.initializeExpandedTokens(added, this.tokenizer.vocabSize);
    return added.length;
  }

  forward(tape, tokenIds, langId, opts = {}) {
    const causal = opts.causal ?? true;
    const len = Math.min(tokenIds.length, this.config.maxSeqLen);
    const ids = tokenIds.slice(0, len);
    const encoded = this.encoder.forward(tape, ids, langId, true);
    const contextualized = this.ablation.useContext ? this.context.forward(tape, encoded, causal) : encoded;

    let tokenSemantics = contextualized;
    let sentenceEmbedding;
    if (this.ablation.useSemantic) {
      const semOut = this.semantic.forwardSequence(tape, contextualized);
      tokenSemantics = semOut.tokenSemantics;
      sentenceEmbedding = semOut.sentenceEmbedding;
    } else {
      sentenceEmbedding = tape.l2Normalize(tape.meanPool(contextualized));
    }

    let finalState = sentenceEmbedding;
    let haltProbs = [];
    let trace = [];
    let memoryRetrievals = [];
    const mem = this.ablation.useMemory ? this.memory : null;

    if (this.ablation.useReasoning) {
      const rOut = this.reasoning.forward(tape, sentenceEmbedding, mem, {
        allowEarlyStop: opts.allowEarlyStop ?? false,
        maxSteps: opts.maxReasoningSteps,
      });
      finalState = rOut.finalState;
      haltProbs = rOut.haltProbs;
      trace = rOut.trace;
      memoryRetrievals = rOut.memoryRetrievals;
    } else if (mem) {
      const ret = mem.retrieve(tape, sentenceEmbedding);
      finalState = tape.l2Normalize(tape.add(sentenceEmbedding, ret.memoryVector));
      memoryRetrievals = ret.retrievals;
    }

    const activeVocab = Math.max(9, this.tokenizer.vocabSize);
    const rawLogits = tape.scale(
      tape.matmulNT(contextualized, this.encoder.tokenEmbedding, activeVocab),
      1 / Math.sqrt(this.config.dModel)
    );
    const logits = this.addActiveOutputBias(tape, rawLogits, activeVocab);
    const reasonedState = tape.l2Normalize(finalState);
    const domainLogits = this.semantic.predictDomain(tape, reasonedState);
    const roleLogits = this.semantic.predictRoles(tape, tokenSemantics);
    const learnedConfidence = this.verifier.forwardConfidence(tape, reasonedState);

    let skillLogits = null;
    let activeSkillOutput = null;
    let selectedSkillId = opts.forcedSkillId ?? null;

    if (this.ablation.useSkillHeads !== false) {
      skillLogits = this.skillRouter.forward(tape, reasonedState);
      if (!selectedSkillId) {
        let bestIdx = 0;
        for (let i = 1; i < skillLogits.data.length; i++) {
          if (skillLogits.data[i] > skillLogits.data[bestIdx]) bestIdx = i;
        }
        selectedSkillId = this.skillRouter.skills[bestIdx]?.id ?? 'language_understanding';
      }
      const head = this.skillHeads.get(selectedSkillId) ?? this.skillHeads.get('language_understanding');
      if (head) {
        activeSkillOutput = {
          skillId: head.skillId,
          ...head.forward(tape, reasonedState, tokenSemantics),
        };
      }
    }

    return {
      encoded,
      contextualized,
      tokenSemantics,
      sentenceEmbedding,
      reasonedState,
      logits,
      domainLogits,
      roleLogits,
      skillLogits,
      selectedSkillId,
      activeSkillOutput,
      haltProbs,
      trace,
      memoryRetrievals,
      learnedConfidence,
    };
  }

  addActiveOutputBias(tape, logits, activeVocab) {
    const [T, V] = logits.shape;
    const lGrad = logits.requiresGrad && !logits.frozen;
    const bGrad = this.outputBias.requiresGrad && !this.outputBias.frozen;
    const req = tape.enabled && (lGrad || bGrad);
    const out = new Tensor([T, V], { requiresGrad: req, name: 'outLogitsBias' });
    for (let i = 0; i < T; i++) {
      const row = i * V;
      for (let j = 0; j < activeVocab; j++) out.data[row + j] = logits.data[row + j] + this.outputBias.data[j];
    }
    if (req) {
      tape.record(() => {
        if (lGrad) for (let i = 0; i < logits.grad.length; i++) logits.grad[i] += out.grad[i];
        if (bGrad) {
          for (let i = 0; i < T; i++) {
            const row = i * V;
            for (let j = 0; j < activeVocab; j++) this.outputBias.grad[j] += out.grad[row + j];
          }
        }
      });
    }
    return out;
  }

  encodeText(tape, text) {
    const lang = this.tokenizer.detectLanguage(text);
    const langId = lang === 'fa' ? 1 : lang === 'mixed' ? 2 : 0;
    const ids = this.tokenizer.encode(text, { addBos: true, addEos: true, maxLen: Math.min(96, this.config.maxSeqLen) });
    return this.forward(tape, ids, langId, { causal: false, allowEarlyStop: true }).reasonedState;
  }

  infer(text, pushToMemory = true, opts = {}) {
    const start = performance.now();
    const tape = new AutogradTape(false);
    const lang = this.tokenizer.detectLanguage(text);
    const langId = lang === 'fa' ? 1 : lang === 'mixed' ? 2 : 0;
    const ids = this.tokenizer.encode(text, {
      addBos: true,
      addEos: false,
      maxLen: this.config.maxSeqLen - 1,
    });
    const out = this.forward(tape, ids, langId, {
      causal: true,
      allowEarlyStop: true,
      forcedSkillId: opts.forcedSkillId,
      maxReasoningSteps: opts.maxReasoningSteps,
    });

    const V = this.tokenizer.vocabSize;
    const lastOffset = (ids.length - 1) * V;
    const lastLogits = out.logits.data.subarray(lastOffset, lastOffset + V);
    const tokProbs = softmaxArray(lastLogits, V);
    const candidates = [];
    for (let i = 9; i < V; i++) {
      candidates.push({ id: i, token: this.tokenizer.tokenText(i), probability: tokProbs[i] });
    }
    candidates.sort((a, b) => b.probability - a.probability);
    const nextTokenPredictions = candidates.slice(0, 6);

    const domProbs = softmaxArray(out.domainLogits.data);
    let bestDom = 0;
    for (let i = 1; i < domProbs.length; i++) if (domProbs[i] > domProbs[bestDom]) bestDom = i;

    const relLogits = this.semantic.predictRelation(tape, out.sentenceEmbedding, out.reasonedState);
    const relProbs = softmaxArray(relLogits.data);
    const predictedRelations = RELATION_LABELS
      .map((relation, idx) => ({ relation, probability: relProbs[idx] ?? 0 }))
      .sort((a, b) => b.probability - a.probability)
      .slice(0, 4);

    // Skill Router Distribution
    let predictedSkill = { id: 'language_understanding', label: 'Language & Semantics (EN/FA)', probability: 1, subTask: null, aux: null };
    let skillDistribution = [];
    if (out.skillLogits) {
      const skProbs = softmaxArray(out.skillLogits.data);
      skillDistribution = this.skillRouter.skills.map((s, idx) => ({
        id: s.id,
        label: s.label,
        probability: skProbs[idx] ?? 0,
      })).sort((a, b) => b.probability - a.probability);
      const topSk = skillDistribution[0];
      const activeHead = this.skillHeads.get(out.selectedSkillId);
      let subTask = null;
      let aux = null;
      if (out.activeSkillOutput && activeHead) {
        const subProbs = softmaxArray(out.activeSkillOutput.subLogits.data);
        let bestSub = 0;
        for (let i = 1; i < subProbs.length; i++) if (subProbs[i] > subProbs[bestSub]) bestSub = i;
        subTask = { label: activeHead.subLabels[bestSub] ?? 'general', probability: subProbs[bestSub] ?? 0 };
        aux = {
          needsToolProb: out.activeSkillOutput.auxProbs.data[0] ?? 0,
          validityProb: out.activeSkillOutput.auxProbs.data[1] ?? 0.5,
          estimatedDifficulty: out.activeSkillOutput.auxProbs.data[2] ?? 0.5,
        };
      }
      predictedSkill = {
        id: out.selectedSkillId ?? topSk?.id ?? 'language_understanding',
        label: activeHead?.label ?? topSk?.label ?? 'Language & Semantics',
        probability: topSk?.probability ?? 0,
        subTask,
        aux,
      };
    }

    const topId = nextTokenPredictions[0]?.id ?? 0;
    const D = this.config.dModel;
    const topEmb = topId > 0 ? this.encoder.tokenEmbedding.data.subarray(topId * D, (topId + 1) * D) : null;
    const uncertainty = this.verifier.evaluate({
      nextTokenLogits: lastLogits,
      activeVocabSize: V,
      tokenTextLookup: (id) => this.tokenizer.tokenText(id),
      domainLogits: out.domainLogits.data,
      domainLabels: DOMAIN_LABELS,
      relationLogits: relLogits.data,
      relationLabels: RELATION_LABELS,
      learnedConfidence: out.learnedConfidence.data[0],
      reasoningState: out.reasonedState.data,
      topTokenEmbedding: topEmb,
      memoryTopScore: out.trace[out.trace.length - 1]?.memoryTopScore ?? 0,
    });

    if (pushToMemory) this.memory.pushShortTermContext(text, out.reasonedState.data);

    let normSq = 0;
    for (let i = 0; i < out.reasonedState.data.length; i++) {
      normSq += out.reasonedState.data[i] * out.reasonedState.data[i];
    }

    // Compute causal next-token NLL directly from this forward pass (zero extra forward pass)
    let inputNllSum = 0;
    let inputNllTokens = 0;
    for (let i = 0; i < ids.length - 1; i++) {
      const targetTok = ids[i + 1];
      if (targetTok < 0 || targetTok >= V) continue;
      const row = i * V;
      let maxVal = -Infinity;
      for (let j = 0; j < V; j++) if (out.logits.data[row + j] > maxVal) maxVal = out.logits.data[row + j];
      let sum = 0;
      for (let j = 0; j < V; j++) sum += Math.exp(out.logits.data[row + j] - maxVal);
      inputNllSum += -(out.logits.data[row + targetTok] - maxVal - Math.log(Math.max(1e-12, sum)));
      inputNllTokens++;
    }

    return {
      inputText: text,
      detectedLanguage: lang,
      tokens: ids.map((id) => ({ id, text: this.tokenizer.tokenText(id) })),
      tokenCount: ids.length,
      contextWindowLimit: this.config.maxSeqLen,
      truncated: this.tokenizer.countTokens(text) > this.config.maxSeqLen - 2,
      nextTokenPredictions,
      inputNllSum,
      inputNllTokens,
      predictedCategory: { label: DOMAIN_LABELS[bestDom] ?? 'general_concept', probability: domProbs[bestDom] ?? 0 },
      predictedSkill,
      skillDistribution,
      predictedRelations,
      semanticEmbeddingNorm: Math.sqrt(normSq),
      reasoningTrace: out.trace,
      stepsExecuted: out.trace.length,
      memoryRetrievals: out.memoryRetrievals,
      uncertainty,
      inferenceTimeMs: performance.now() - start,
    };
  }

  /**
   * Real autoregressive causal language generation from the neural model's own weights.
   * Reports generated tokens, mean log-probability, and perplexity without template fallback.
   */
  generateText(prompt, opts = {}) {
    const {
      maxNewTokens = 16,
      temperature = 0.7,
      topK = 8,
      seed = 42,
    } = opts;
    const start = performance.now();
    const tape = new AutogradTape(false);
    const rng = new SeededRNG(seed);
    const lang = this.tokenizer.detectLanguage(prompt);
    const langId = lang === 'fa' ? 1 : lang === 'mixed' ? 2 : 0;
    const ids = this.tokenizer.encode(prompt, {
      addBos: true,
      addEos: false,
      maxLen: Math.max(8, this.config.maxSeqLen - maxNewTokens - 1),
    });

    const generatedIds = [];
    let totalNll = 0;
    const V = this.tokenizer.vocabSize;

    for (let step = 0; step < maxNewTokens; step++) {
      if (ids.length >= this.config.maxSeqLen) break;
      const out = this.forward(tape, ids, langId, { causal: true, allowEarlyStop: true });
      const lastOffset = (ids.length - 1) * V;
      const logits = out.logits.data.subarray(lastOffset, lastOffset + V);

      // Mask special control tokens except EOS
      const scaled = new Float32Array(V);
      const invT = 1 / Math.max(0.05, temperature);
      for (let i = 0; i < V; i++) {
        if (i < 9 && i !== SPECIAL_IDS.EOS) scaled[i] = -1e9;
        else scaled[i] = logits[i] * invT;
      }
      const probs = softmaxArray(scaled, V);

      let chosenId = SPECIAL_IDS.EOS;
      if (temperature <= 0.05 || topK <= 1) {
        let best = SPECIAL_IDS.EOS;
        let bestP = -1;
        for (let i = 0; i < V; i++) {
          if (probs[i] > bestP) {
            bestP = probs[i];
            best = i;
          }
        }
        chosenId = best;
      } else {
        const cand = [];
        for (let i = 0; i < V; i++) {
          if (i >= 9 || i === SPECIAL_IDS.EOS) cand.push({ id: i, p: probs[i] });
        }
        cand.sort((a, b) => b.p - a.p);
        const slice = cand.slice(0, Math.min(topK, cand.length));
        const sumP = slice.reduce((acc, c) => acc + c.p, 0);
        let r = rng.next() * sumP;
        chosenId = slice[0]?.id ?? SPECIAL_IDS.EOS;
        for (const c of slice) {
          r -= c.p;
          if (r <= 0) {
            chosenId = c.id;
            break;
          }
        }
      }

      const chosenProb = Math.max(1e-12, probs[chosenId]);
      totalNll -= Math.log(chosenProb);
      if (chosenId === SPECIAL_IDS.EOS) break;
      generatedIds.push(chosenId);
      ids.push(chosenId);
    }

    const generatedText = this.tokenizer.decode(generatedIds, true);
    const meanNll = generatedIds.length > 0 ? totalNll / generatedIds.length : 0;
    const perplexity = generatedIds.length > 0 ? Math.exp(Math.min(20, meanNll)) : Infinity;

    return {
      prompt,
      generatedText,
      generatedTokens: generatedIds.map((id) => ({ id, text: this.tokenizer.tokenText(id) })),
      tokenCount: generatedIds.length,
      perplexity,
      generationTimeMs: performance.now() - start,
    };
  }

  scaleToPreset(nextPreset) {
    const next = new NLCModel(nextPreset, this.ablation, this.seed);
    const tokState = this.tokenizer.serialize();
    tokState.vocabCapacity = next.config.vocabCapacity;
    next.tokenizer = BilingualTokenizer.deserialize(tokState);
    next.encoder.activeVocabSize = next.tokenizer.vocabSize;

    // Preserve any dynamically registered custom skills
    for (const [skillId, head] of this.skillHeads.entries()) {
      if (!next.skillHeads.has(skillId)) {
        next.registerSkill(head.serializeMeta());
      }
    }

    const oldMap = new Map(this.getTrainableParameters(false).map((p) => [p.name, p]));
    for (const np of next.getTrainableParameters(false)) {
      const op = oldMap.get(np.name);
      if (!op) continue;
      if (op.shape.length === 1 && np.shape.length === 1) {
        const n = Math.min(op.shape[0], np.shape[0]);
        np.data.set(op.data.subarray(0, n));
      } else if (op.shape.length === 2 && np.shape.length === 2) {
        const rows = Math.min(op.shape[0], np.shape[0]);
        const cols = Math.min(op.shape[1], np.shape[1]);
        const oStride = op.shape[1];
        const nStride = np.shape[1];
        for (let r = 0; r < rows; r++) {
          np.data.set(op.data.subarray(r * oStride, r * oStride + cols), r * nStride);
        }
      }
    }
    for (const ep of this.memory.getEpisodicStore()) {
      const emb = new Float32Array(next.config.dModel);
      emb.set(ep.embedding.subarray(0, Math.min(ep.embedding.length, next.config.dModel)));
      next.memory.recordEpisode(ep.id, ep.label, ep.text, emb, ep.outcome);
    }
    return next;
  }

  serializeState() {
    const tensors = this.getTrainableParameters(false).map((p) => ({
      name: p.name,
      module: p.module,
      shape: [...p.shape],
      frozen: Boolean(p.frozen),
      data: new Float32Array(p.data),
    }));
    const episodic = this.memory.getEpisodicStore().map((e) => ({
      ...e,
      embedding: new Float32Array(e.embedding),
    }));
    const skillModules = Array.from(this.skillHeads.values()).map((h) => h.serializeMeta());
    return {
      version: '5.5',
      archVersion: this.archVersion,
      config: { ...this.config },
      ablation: { ...this.ablation },
      tokenizer: this.tokenizer.serialize(),
      skillModules,
      tensors,
      episodic,
    };
  }

  static deserializeState(state) {
    const preset = state?.config?.preset && MODEL_PRESETS[state.config.preset] ? state.config.preset : 'small';
    const model = new NLCModel(preset, state?.ablation ?? DEFAULT_ABLATION);
    if (state?.tokenizer) {
      model.tokenizer = BilingualTokenizer.deserialize(state.tokenizer);
      model.encoder.activeVocabSize = model.tokenizer.vocabSize;
    }
    for (const sm of state?.skillModules ?? []) {
      if (!model.skillHeads.has(sm.id)) model.registerSkill(sm);
    }
    const savedMap = new Map((state?.tensors ?? []).map((t) => [t.name, t]));
    for (const p of model.getTrainableParameters(false)) {
      const s = savedMap.get(p.name);
      if (!s) continue;
      if (s.data.length === p.data.length) {
        p.data.set(s.data);
      } else if (s.shape?.length === 2 && p.shape.length === 2) {
        // Graceful v1.0 -> v5.5 upgrade (e.g., domainHead 12 -> 22, posEmbedding 64 -> 128)
        const rows = Math.min(s.shape[0], p.shape[0]);
        const cols = Math.min(s.shape[1], p.shape[1]);
        const sCols = s.shape[1];
        const pCols = p.shape[1];
        for (let r = 0; r < rows; r++) {
          p.data.set(s.data.subarray(r * sCols, r * sCols + cols), r * pCols);
        }
      } else if (s.shape?.length === 1 && p.shape.length === 1) {
        const n = Math.min(s.data.length, p.data.length);
        p.data.set(s.data.subarray(0, n));
      }
      if (typeof s.frozen === 'boolean') p.frozen = s.frozen;
    }
    for (const ep of state?.episodic ?? []) {
      const emb = new Float32Array(model.config.dModel);
      emb.set(ep.embedding.subarray(0, Math.min(ep.embedding.length, model.config.dModel)));
      model.memory.recordEpisode(ep.id, ep.label, ep.text, emb, ep.outcome);
    }
    return model;
  }
}

// ---- Training Configuration & Trainer ----
export const DEFAULT_TRAIN_CONFIG = {
  epochs: 8,
  batchSize: 6,
  learningRate: 0.003,
  minLearningRate: 0.0003,
  warmupSteps: 5,
  weightDecay: 0.01,
  gradClipNorm: 1.0,
  lmWeight: 0.8,
  mlmWeight: 0.25,
  contrastiveWeight: 1.4,
  relationWeight: 1.2,
  skillWeight: 1.3,
  routerWeight: 1.0,
  haltingWeight: 0.15,
  ewcWeight: 0.0,
  trainingScope: 'full',
  targetSkillId: null,
  earlyStoppingPatience: 0, // 0 = disabled, >0 = stop after N non-improving val epochs
  maxSeqLen: 64,
};

export function inferSkillForExample(ex, model) {
  if (ex.task_type) {
    const t = String(ex.task_type).toLowerCase();
    if (model?.skillHeads?.has(t)) return t;
    if (t.includes('math') || t.includes('arith') || t.includes('algebra') || t.includes('geom')) return 'math_reasoning';
    if (t.includes('astro') || t.includes('space') || t.includes('planet') || t.includes('cosmo')) return 'astronomy_space';
    if (t.includes('code') || t.includes('prog') || t.includes('debug') || t.includes('python') || t.includes('js')) return 'programming_software';
    if (t.includes('read') || t.includes('doc') || t.includes('summar') || t.includes('writ') || t.includes('translat')) return 'reading_writing';
    if (t.includes('logic') || t.includes('reason') || t.includes('syllog')) return 'general_reasoning';
  }
  const dom = String(ex.domain ?? ex.category ?? '').toLowerCase();
  if (dom.includes('math')) return 'math_reasoning';
  if (dom.includes('astro') || dom.includes('space')) return 'astronomy_space';
  if (dom.includes('program') || dom.includes('comput') || dom.includes('software')) return 'programming_software';
  if (dom.includes('read') || dom.includes('writ') || dom.includes('doc') || dom.includes('translat')) return 'reading_writing';
  if (dom.includes('time_logic') || dom.includes('negative_contradiction')) return 'general_reasoning';
  if (model?.skillHeads?.has(dom)) return dom;
  return 'language_understanding';
}

export function inferSubTaskIndex(ex, head) {
  if (!head) return 0;
  const sub = String(ex.sub_task ?? ex.subTask ?? '').toLowerCase();
  if (sub) {
    const idx = head.subLabels.indexOf(sub);
    if (idx >= 0) return idx;
  }
  const txt = `${ex.task_type ?? ''} ${ex.input ?? ''} ${ex.category ?? ''}`.toLowerCase();
  for (let i = 0; i < head.subLabels.length; i++) {
    const k = head.subLabels[i].split('_')[0];
    if (k && txt.includes(k)) return i;
  }
  return 0;
}

export class NLCTrainer {
  constructor(model, optimizer = null) {
    this.model = model;
    this.history = [];
    this.rng = new SeededRNG(42);
    this.optimizer = optimizer ?? new AdamWOptimizer(model.getTrainableParameters(false));
    this.anchorWeights = null;
  }

  rebindOptimizer() {
    this.optimizer.rebindParameters(this.model.getTrainableParameters(false));
  }

  snapshotAnchorWeights() {
    this.anchorWeights = new Map();
    for (const p of this.model.getTrainableParameters(false)) {
      this.anchorWeights.set(p.name, new Float32Array(p.data));
    }
  }

  evaluateValidation(valExamples, maxSeqLen = 64) {
    if (!valExamples || valExamples.length === 0) {
      return { valLoss: 0, anchorAccuracy: 0, skillAccuracy: 0 };
    }
    const tape = new AutogradTape(false);
    let totalLoss = 0;
    let domCorrect = 0, domTotal = 0;
    let skillCorrect = 0, skillTotal = 0;

    for (const ex of valExamples) {
      const lang = this.model.tokenizer.detectLanguage(ex.input);
      const langId = lang === 'fa' ? 1 : lang === 'mixed' ? 2 : 0;
      const trainText = ex.target && ex.input !== ex.target && !String(ex.input).endsWith(String(ex.target))
        ? `${ex.input} ${SPECIAL_TOKENS.SEP} ${ex.target}`
        : ex.input;
      const ids = this.model.tokenizer.encode(trainText, {
        addBos: true,
        addEos: true,
        maxLen: Math.min(maxSeqLen, this.model.config.maxSeqLen),
      });
      if (ids.length < 2) continue;

      const xIds = ids.slice(0, ids.length - 1);
      const yIds = ids.slice(1);
      const targetSkillId = inferSkillForExample(ex, this.model);
      const out = this.model.forward(tape, xIds, langId, {
        causal: true,
        allowEarlyStop: true,
        forcedSkillId: targetSkillId,
      });

      let loss = tape.crossEntropyLoss(out.logits, yIds).data[0];

      const domLabel = ex.domain ?? ex.category;
      if (domLabel) {
        const dIdx = DOMAIN_LABELS.indexOf(domLabel);
        if (dIdx >= 0) {
          loss += 0.5 * tape.crossEntropyLoss(out.domainLogits, [dIdx]).data[0];
          let predD = 0;
          for (let i = 1; i < out.domainLogits.data.length; i++) {
            if (out.domainLogits.data[i] > out.domainLogits.data[predD]) predD = i;
          }
          if (predD === dIdx) domCorrect++;
          domTotal++;
        }
      }

      if (out.skillLogits) {
        const sIdx = this.model.skillRouter.getSkillIndex(targetSkillId);
        if (sIdx >= 0) {
          loss += 0.5 * tape.crossEntropyLoss(out.skillLogits, [sIdx]).data[0];
          let predS = 0;
          for (let i = 1; i < out.skillLogits.data.length; i++) {
            if (out.skillLogits.data[i] > out.skillLogits.data[predS]) predS = i;
          }
          if (predS === sIdx) skillCorrect++;
          skillTotal++;
        }
      }
      totalLoss += loss;
    }

    return {
      valLoss: totalLoss / Math.max(1, valExamples.length),
      anchorAccuracy: domTotal > 0 ? domCorrect / domTotal : 0,
      skillAccuracy: skillTotal > 0 ? skillCorrect / skillTotal : 0,
    };
  }

  computeExampleGradients(ex, cfg, batchScale) {
    const tape = new AutogradTape(true);
    const lang = this.model.tokenizer.detectLanguage(ex.input);
    const langId = lang === 'fa' ? 1 : lang === 'mixed' ? 2 : 0;
    const trainText = ex.target && ex.input !== ex.target && !String(ex.input).endsWith(String(ex.target))
      ? `${ex.input} ${SPECIAL_TOKENS.SEP} ${ex.target}`
      : ex.input;
    const seqCap = Math.min(cfg.maxSeqLen ?? 64, this.model.config.maxSeqLen);
    const ids = this.model.tokenizer.encode(trainText, { addBos: true, addEos: true, maxLen: seqCap });
    if (ids.length < 2) {
      return { totalLoss: 0, lmLoss: 0, contrastiveLoss: 0, relationLoss: 0, skillLoss: 0, domainMatched: false };
    }

    const xIds = ids.slice(0, ids.length - 1);
    const yIds = ids.slice(1);
    const targetSkillId = inferSkillForExample(ex, this.model);
    const out = this.model.forward(tape, xIds, langId, {
      causal: true,
      allowEarlyStop: false,
      forcedSkillId: targetSkillId,
    });

    const losses = [];
    const lmLoss = tape.crossEntropyLoss(out.logits, yIds);
    losses.push({ tensor: lmLoss, weight: cfg.lmWeight * batchScale });

    if (cfg.mlmWeight > 0 && ids.length >= 6 && this.rng.next() < 0.5) {
      const mPos = 2 + Math.floor(this.rng.next() * (ids.length - 3));
      const trueTok = ids[mPos];
      const masked = [...ids];
      masked[mPos] = SPECIAL_IDS.MASK;
      const mOut = this.model.forward(tape, masked, langId, { causal: false, allowEarlyStop: true, forcedSkillId: targetSkillId });
      const mTargets = new Array(masked.length).fill(-1);
      mTargets[mPos] = trueTok;
      losses.push({ tensor: tape.crossEntropyLoss(mOut.logits, mTargets), weight: cfg.mlmWeight * batchScale });
    }

    let domainMatched = false;
    let relationLossVal = 0;
    const domLabel = ex.domain ?? ex.category;
    if (domLabel) {
      const dIdx = DOMAIN_LABELS.indexOf(domLabel);
      if (dIdx >= 0) {
        const dLoss = tape.crossEntropyLoss(out.domainLogits, [dIdx]);
        losses.push({ tensor: dLoss, weight: cfg.relationWeight * batchScale });
        relationLossVal += dLoss.data[0];
        let predD = 0;
        for (let i = 1; i < out.domainLogits.data.length; i++) {
          if (out.domainLogits.data[i] > out.domainLogits.data[predD]) predD = i;
        }
        domainMatched = predD === dIdx;
        losses.push({ tensor: tape.binaryCrossEntropy(out.learnedConfidence, domainMatched ? 1 : 0), weight: 0.1 * batchScale });
      }
    }

    // Skill Router & Skill-Specific Head Loss
    let skillLossVal = 0;
    if (out.skillLogits && (cfg.routerWeight ?? 1) > 0) {
      const sIdx = this.model.skillRouter.getSkillIndex(targetSkillId);
      if (sIdx >= 0) {
        const rLoss = tape.crossEntropyLoss(out.skillLogits, [sIdx]);
        losses.push({ tensor: rLoss, weight: (cfg.routerWeight ?? 1.0) * batchScale });
        skillLossVal += rLoss.data[0];
      }
    }
    if (out.activeSkillOutput && (cfg.skillWeight ?? 1.2) > 0) {
      const head = this.model.skillHeads.get(targetSkillId);
      if (head) {
        const subIdx = inferSubTaskIndex(ex, head);
        const sLoss = tape.crossEntropyLoss(out.activeSkillOutput.subLogits, [subIdx]);
        losses.push({ tensor: sLoss, weight: (cfg.skillWeight ?? 1.2) * batchScale });
        skillLossVal += sLoss.data[0];

        const needsTool = head.supportsTools && (ex.verification?.method === 'numeric_or_rule_based' || ex.verification?.method === 'js_sandbox' || targetSkillId === 'math_reasoning' || targetSkillId === 'programming_software') ? 1 : 0;
        const isValid = ex.label === false || ex.verification?.expected_valid === false ? 0 : 1;
        const diff = Math.max(0, Math.min(1, ((ex.difficulty ?? 2) - 1) / 4));
        const auxLoss = tape.mseLoss(out.activeSkillOutput.auxProbs, [needsTool, isValid, diff]);
        losses.push({ tensor: auxLoss, weight: 0.35 * (cfg.skillWeight ?? 1.2) * batchScale });
      }
    }

    let contrastiveLossVal = 0;
    if (ex.pairText && ex.pairSimilarity !== undefined && cfg.contrastiveWeight > 0) {
      const pLang = this.model.tokenizer.detectLanguage(ex.pairText);
      const pLangId = pLang === 'fa' ? 1 : pLang === 'mixed' ? 2 : 0;
      const pIds = this.model.tokenizer.encode(ex.pairText, { addBos: true, addEos: true, maxLen: seqCap });
      const pOut = this.model.forward(tape, pIds, pLangId, { causal: true, allowEarlyStop: true, forcedSkillId: targetSkillId });
      const cLoss = tape.cosineTargetLoss(out.reasonedState, pOut.reasonedState, ex.pairSimilarity);
      losses.push({ tensor: cLoss, weight: cfg.contrastiveWeight * batchScale });
      contrastiveLossVal = cLoss.data[0];
    }

    if (ex.relations && ex.relations.length > 0 && cfg.relationWeight > 0) {
      const rel = ex.relations[Math.floor(this.rng.next() * ex.relations.length)];
      const relIdx = RELATION_LABELS.indexOf(rel.relation);
      if (relIdx >= 0) {
        const sVec = this.model.encodeText(tape, rel.source);
        const tVec = this.model.encodeText(tape, rel.target);
        const relLogits = this.model.semantic.predictRelation(tape, sVec, tVec);
        const rLoss = tape.crossEntropyLoss(relLogits, [relIdx]);
        losses.push({ tensor: rLoss, weight: cfg.relationWeight * batchScale });
        relationLossVal += rLoss.data[0];
      }
    }

    if (out.haltProbs.length > 0 && cfg.haltingWeight > 0) {
      const lastHalt = out.haltProbs.length - 1;
      for (let i = 0; i < out.haltProbs.length; i++) {
        const targetHalt = i === lastHalt ? 0.9 : 0.2;
        losses.push({
          tensor: tape.binaryCrossEntropy(out.haltProbs[i], targetHalt),
          weight: (cfg.haltingWeight / out.haltProbs.length) * batchScale,
        });
      }
    }

    const total = tape.weightedSum(losses);
    tape.backward(total);

    // Optional EWC / L2 anchor penalty against pre-finetune weights to mitigate catastrophic forgetting
    if (cfg.ewcWeight > 0 && this.anchorWeights) {
      for (const p of this.model.getTrainableParameters(true)) {
        if (p.frozen || !p.requiresGrad) continue;
        const anchor = this.anchorWeights.get(p.name);
        if (!anchor || anchor.length !== p.data.length) continue;
        const lam = cfg.ewcWeight * batchScale;
        for (let i = 0; i < p.data.length; i++) {
          p.grad[i] += lam * (p.data[i] - anchor[i]);
        }
      }
    }

    if (this.model.ablation.useMemory) {
      this.model.memory.recordEpisode(
        ex.id,
        ex.domain ?? ex.category ?? ex.language ?? 'episode',
        ex.input,
        out.reasonedState.data,
        domainMatched ? 'success' : 'neutral'
      );
    }

    return {
      totalLoss: total.data[0] / batchScale,
      lmLoss: lmLoss.data[0],
      contrastiveLoss: contrastiveLossVal,
      relationLoss: relationLossVal,
      skillLoss: skillLossVal,
      domainMatched,
    };
  }

  train(trainExamples, valExamples, config = DEFAULT_TRAIN_CONFIG, callbacks = null) {
    const start = performance.now();
    const cfg = { ...DEFAULT_TRAIN_CONFIG, ...config };

    // Auto-register any custom skills present in the dataset
    for (const ex of trainExamples) {
      if (ex.task_type && !this.model.skillHeads.has(ex.task_type)) {
        const mapped = inferSkillForExample(ex, this.model);
        if (mapped === 'language_understanding' && !['language_understanding', 'semantic_learning', 'sentence', 'vocabulary', 'qa'].includes(ex.task_type)) {
          this.model.registerSkill({
            id: ex.task_type,
            label: ex.task_type.replace(/_/g, ' '),
            domain: ex.domain ?? 'general_concept',
            subLabels: ['core', 'reasoning', 'verification'],
            supportsTools: Boolean(ex.verification?.method),
            description: `Dynamically registered skill head for ${ex.task_type}`,
          });
        }
      }
    }

    this.rebindOptimizer();
    const scope = this.model.applyTrainingScope(cfg.trainingScope ?? 'full', cfg.targetSkillId ?? null);
    if (cfg.ewcWeight > 0) this.snapshotAnchorWeights();

    const corpus = [];
    for (const ex of trainExamples) {
      corpus.push(ex.input);
      if (ex.target) corpus.push(ex.target);
      if (ex.pairText) corpus.push(ex.pairText);
    }
    if (!scope.freezeModules.includes('LanguageEncoder')) {
      this.model.expandVocabularyFromCorpus(corpus, 256);
    }

    const beforeVal = this.evaluateValidation(valExamples, cfg.maxSeqLen);
    const stepsPerEpoch = Math.max(1, Math.ceil(trainExamples.length / cfg.batchSize));
    const totalSteps = cfg.epochs * stepsPerEpoch;
    let cancelled = false;
    let earlyStopped = false;
    let bestValLoss = Infinity;
    let patienceCounter = 0;
    let overfittingDetected = false;

    for (let ep = 1; ep <= cfg.epochs; ep++) {
      if (callbacks?.shouldCancel?.()) {
        cancelled = true;
        break;
      }
      const order = trainExamples.map((_, idx) => idx);
      for (let i = order.length - 1; i > 0; i--) {
        const j = Math.floor(this.rng.next() * (i + 1));
        const tmp = order[i];
        order[i] = order[j];
        order[j] = tmp;
      }

      let epLoss = 0, epLm = 0, epCont = 0, epRel = 0, epSkill = 0, epGrad = 0, lr = cfg.learningRate, batches = 0;
      for (let k = 0; k < order.length; k += cfg.batchSize) {
        if (callbacks?.shouldCancel?.()) {
          cancelled = true;
          break;
        }
        const batch = order.slice(k, k + cfg.batchSize);
        const scale = 1 / batch.length;
        this.optimizer.zeroGrad();
        let bLoss = 0;
        for (const idx of batch) {
          const res = this.computeExampleGradients(trainExamples[idx], cfg, scale);
          bLoss += res.totalLoss * scale;
          epLm += res.lmLoss * scale;
          epCont += res.contrastiveLoss * scale;
          epRel += res.relationLoss * scale;
          epSkill += res.skillLoss * scale;
        }
        const activeParams = this.model.getTrainableParameters(true);
        const gradNorm = clipGradNorm(activeParams, cfg.gradClipNorm);
        lr = this.optimizer.getScheduledLR(cfg.learningRate, cfg.minLearningRate, cfg.warmupSteps, totalSteps);
        this.optimizer.step(lr, cfg.weightDecay, 0.9, 0.999, 1e-8, scope.lrScales);
        epLoss += bLoss;
        epGrad += gradNorm;
        batches++;
        callbacks?.onStepComplete?.(this.optimizer.stepCount, totalSteps, bLoss);
      }
      if (cancelled) break;

      const valEval = this.evaluateValidation(valExamples, cfg.maxSeqLen);
      const meanTrainLoss = epLoss / Math.max(1, batches);
      const overfitGap = valEval.valLoss - meanTrainLoss;
      if (valExamples.length > 0 && overfitGap > 0.35 && valEval.valLoss > bestValLoss) {
        overfittingDetected = true;
      }
      if (valEval.valLoss < bestValLoss - 1e-4) {
        bestValLoss = valEval.valLoss;
        patienceCounter = 0;
      } else {
        patienceCounter++;
      }

      const point = {
        step: this.optimizer.stepCount,
        epoch: ep,
        trainLoss: meanTrainLoss,
        valLoss: valEval.valLoss,
        lmLoss: epLm / Math.max(1, batches),
        contrastiveLoss: epCont / Math.max(1, batches),
        relationLoss: epRel / Math.max(1, batches),
        skillLoss: epSkill / Math.max(1, batches),
        valSkillAccuracy: valEval.skillAccuracy,
        valDomainAccuracy: valEval.anchorAccuracy,
        gradNorm: epGrad / Math.max(1, batches),
        learningRate: lr,
        overfittingWarning: overfittingDetected,
        timestamp: Date.now(),
      };
      this.history.push(point);
      callbacks?.onEpochComplete?.(point, this.model);

      if (cfg.earlyStoppingPatience > 0 && valExamples.length > 0 && patienceCounter >= cfg.earlyStoppingPatience) {
        earlyStopped = true;
        break;
      }
    }

    // Restore unfrozen state after training
    this.model.applyTrainingScope('full');

    const afterVal = this.evaluateValidation(valExamples, cfg.maxSeqLen);
    const retentionDelta = afterVal.anchorAccuracy - beforeVal.anchorAccuracy;
    return {
      history: [...this.history],
      forgetting: {
        anchorAccuracyBefore: beforeVal.anchorAccuracy,
        anchorAccuracyAfter: afterVal.anchorAccuracy,
        skillAccuracyBefore: beforeVal.skillAccuracy,
        skillAccuracyAfter: afterVal.skillAccuracy,
        retentionDelta,
        forgettingDetected: retentionDelta < -0.15,
      },
      overfittingDetected,
      earlyStopped,
      cancelled,
      durationMs: performance.now() - start,
    };
  }
}
