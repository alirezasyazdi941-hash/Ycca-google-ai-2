/**
 * YCCA / NLC v5.5 — Universal Dataset Manager & Anti-Leakage Dataset-to-Training Pipeline
 * Supports JSON (v5.5, NLC v1.0, YCCA-APCA v2), JSONL, CSV, and plain TXT/Documents.
 * Author: Alireza Pourhossein Yazdi
 */
'use strict';

import { DOMAIN_LABELS, CORE_SKILL_DEFINITIONS } from './nlc-core-v55.js';

export const DATASET_SCHEMA_V55 = 'ycca-nlc-dataset/v5.5';
const PERSIAN_RE = /[\u0600-\u06FF\u0750-\u077F\uFB50-\uFDFF\uFE70-\uFEFF]/;

export function normalizeForComparison(text) {
  let s = String(text ?? '').normalize('NFC').toLowerCase().trim();
  s = s.replace(/ي/g, 'ی').replace(/ك/g, 'ک').replace(/ة/g, 'ه');
  const fa = '۰۱۲۳۴۵۶۷۸۹';
  for (let i = 0; i < 10; i++) s = s.replaceAll(fa[i], String(i));
  return s.replace(/\s+/g, ' ');
}

export function computeGroupSignature(ex) {
  if (ex.group_id) return `gid:${ex.group_id}`;
  if (ex.source?.doc_id) return `doc:${ex.source.doc_id}`;
  // Strip numbers & punctuation to group template-similar math/logic instances together
  const base = normalizeForComparison(ex.input)
    .replace(/\d+(\.\d+)?/g, '#')
    .replace(/[^\p{L}#\s]/gu, '')
    .trim();
  return `tpl:${base.slice(0, 72)}`;
}

export function detectLanguageSimple(text) {
  let fa = 0, en = 0;
  for (const ch of String(text ?? '')) {
    if (PERSIAN_RE.test(ch)) fa++;
    else if (/[a-zA-Z]/.test(ch)) en++;
  }
  if (fa > 0 && en > 0) return 'mixed';
  if (fa > 0) return 'fa';
  return 'en';
}

export function inferDomainAndTask(record) {
  const txt = `${record.task_type ?? ''} ${record.domain ?? ''} ${record.category ?? ''} ${record.input ?? ''} ${record.context ?? ''}`.toLowerCase();
  if (record.task_type && CORE_SKILL_DEFINITIONS.some((s) => s.id === record.task_type)) {
    const def = CORE_SKILL_DEFINITIONS.find((s) => s.id === record.task_type);
    return { task_type: def.id, domain: record.domain ?? record.category ?? def.domain };
  }
  if (/(\bcalculate\b|\bsolve\b|\bequation\b|\balgebra\b|\bgeometry\b|\bprobability\b|معادله|حساب|ریاضی|احتمال|هندسه|\d+\s*[+\-*/^]\s*\d+)/i.test(txt)) {
    return { task_type: 'math_reasoning', domain: record.domain ?? 'mathematics' };
  }
  if (/(\bplanet\b|\bstar\b|\bgalaxy\b|\bkepler\b|\bparsec\b|\bau\b|\borbit\b|\bsolar\b|\bredshift\b|سیاره|ستاره|کهکشان|نجوم|مدار|منظومه)/i.test(txt)) {
    return { task_type: 'astronomy_space', domain: record.domain ?? 'astronomy_space' };
  }
  if (/(\bdef \b|\bfunction \b|\bconst \b|\bimport \b|\bpython\b|\bjavascript\b|\bhtml\b|\bcss\b|\bdebug\b|\bbug\b|\bcomplexity\b|کد|پایتون|جاوااسکریپت|الگوریتم)/i.test(txt)) {
    return { task_type: 'programming_software', domain: record.domain ?? 'programming_software' };
  }
  if (record.context && String(record.context).length > 120 || /(\bsummarize\b|\bdocument\b|\bpassage\b|\btranslate\b|خلاصه|ترجمه|متن|سند)/i.test(txt)) {
    return { task_type: 'reading_writing', domain: record.domain ?? 'reading_writing' };
  }
  if (/(\ball .+ are\b|\bif .+ then\b|\bsyllogism\b|آنگاه|هر .+ یک .+ است)/i.test(txt)) {
    return { task_type: 'general_reasoning', domain: record.domain ?? record.category ?? 'time_logic' };
  }
  const dom = record.domain ?? record.category ?? 'general_concept';
  return {
    task_type: record.task_type ?? 'language_understanding',
    domain: DOMAIN_LABELS.includes(dom) ? dom : 'general_concept',
  };
}

export async function computeSha256Fingerprint(obj) {
  const canonical = JSON.stringify(obj);
  if (typeof crypto !== 'undefined' && crypto.subtle?.digest) {
    try {
      const bytes = new TextEncoder().encode(canonical);
      const buf = await crypto.subtle.digest('SHA-256', bytes);
      return Array.from(new Uint8Array(buf)).map((b) => b.toString(16).padStart(2, '0')).join('');
    } catch {
      // fall through
    }
  }
  // Deterministic 64-bit FNV-1a fallback when WebCrypto is unavailable
  let h1 = 0x811c9dc5, h2 = 0x9e3779b9;
  for (let i = 0; i < canonical.length; i++) {
    const c = canonical.charCodeAt(i);
    h1 = Math.imul(h1 ^ c, 0x01000193) >>> 0;
    h2 = Math.imul(h2 ^ (c + i), 0x85ebca6b) >>> 0;
  }
  return `fnv-${h1.toString(16).padStart(8, '0')}${h2.toString(16).padStart(8, '0')}`;
}

function parseCSV(text) {
  const rows = [];
  let row = [];
  let cell = '';
  let inQuotes = false;
  for (let i = 0; i < text.length; i++) {
    const ch = text[i];
    if (inQuotes) {
      if (ch === '"' && text[i + 1] === '"') {
        cell += '"';
        i++;
      } else if (ch === '"') {
        inQuotes = false;
      } else {
        cell += ch;
      }
    } else if (ch === '"') {
      inQuotes = true;
    } else if (ch === ',') {
      row.push(cell.trim());
      cell = '';
    } else if (ch === '\n' || ch === '\r') {
      if (ch === '\r' && text[i + 1] === '\n') i++;
      row.push(cell.trim());
      if (row.some((c) => c.length > 0)) rows.push(row);
      row = [];
      cell = '';
    } else {
      cell += ch;
    }
  }
  if (cell.length > 0 || row.length > 0) {
    row.push(cell.trim());
    if (row.some((c) => c.length > 0)) rows.push(row);
  }
  if (rows.length < 2) return [];
  const headers = rows[0].map((h) => h.trim());
  return rows.slice(1).map((vals, idx) => {
    const obj = { id: `csv_${idx + 1}` };
    headers.forEach((h, j) => {
      if (h) obj[h] = vals[j] ?? '';
    });
    return obj;
  });
}

/**
 * Multi-format raw parser with automatic schema detection.
 */
export function parseDatasetInput(rawText, opts = {}) {
  const text = String(rawText ?? '').trim();
  const formatHint = opts.format ?? 'auto';
  const errors = [];
  const warnings = [];
  let detectedFormat = formatHint;
  let detectedSchema = 'unknown';
  let datasetName = opts.name ?? 'Custom Dataset';
  let sourceMeta = { dataset: opts.sourceName ?? 'user_import', license: opts.license ?? 'unspecified' };
  let rawRecords = [];

  if (!text) {
    return { ok: false, detectedFormat: 'empty', detectedSchema, datasetName, sourceMeta, rawRecords: [], errors: ['Input is empty.'], warnings };
  }

  const tryJson = formatHint === 'json' || (formatHint === 'auto' && (text.startsWith('{') || text.startsWith('[')));
  if (tryJson) {
    try {
      const parsed = JSON.parse(text);
      detectedFormat = 'json';
      if (Array.isArray(parsed)) {
        detectedSchema = 'json-array';
        rawRecords = parsed;
      } else if (parsed && typeof parsed === 'object') {
        if (parsed.schemaVersion === DATASET_SCHEMA_V55 || parsed.schema_version === DATASET_SCHEMA_V55) {
          detectedSchema = DATASET_SCHEMA_V55;
          datasetName = parsed.name ?? parsed.metadata?.name ?? datasetName;
          sourceMeta = parsed.source ?? parsed.metadata ?? sourceMeta;
          rawRecords = parsed.examples ?? parsed.samples ?? [];
        } else if (parsed.schema_version === '1.0' || Array.isArray(parsed.examples)) {
          detectedSchema = 'nlc-schema/1.0';
          datasetName = parsed.name ?? datasetName;
          rawRecords = parsed.examples ?? [];
        } else if (parsed.schemaVersion === 'ycca-apca-dataset/v2' || Array.isArray(parsed.samples)) {
          detectedSchema = 'ycca-apca-dataset/v2';
          datasetName = parsed.metadata?.name ?? datasetName;
          rawRecords = parsed.samples ?? [];
        } else if (parsed.input || parsed.prompt || parsed.text) {
          detectedSchema = 'single-record-json';
          rawRecords = [parsed];
        } else {
          errors.push('JSON object does not contain examples/samples/input fields.');
        }
      }
      return { ok: errors.length === 0, detectedFormat, detectedSchema, datasetName, sourceMeta, rawRecords, errors, warnings };
    } catch (e) {
      if (formatHint === 'json') {
        return { ok: false, detectedFormat: 'json', detectedSchema, datasetName, sourceMeta, rawRecords: [], errors: [`Invalid JSON: ${e.message}`], warnings };
      }
      // Fall through to JSONL if auto
    }
  }

  // Try JSONL
  const lines = text.split(/\r?\n/).map((l) => l.trim()).filter(Boolean);
  if (formatHint === 'jsonl' || (formatHint === 'auto' && lines.length > 0 && lines[0].startsWith('{'))) {
    let allJson = true;
    const recs = [];
    for (let i = 0; i < lines.length; i++) {
      try {
        recs.push(JSON.parse(lines[i]));
      } catch (e) {
        allJson = false;
        if (formatHint === 'jsonl') errors.push(`JSONL line ${i + 1}: ${e.message}`);
        break;
      }
    }
    if (allJson && recs.length > 0) {
      detectedFormat = 'jsonl';
      detectedSchema = 'jsonl-records';
      rawRecords = recs;
      return { ok: true, detectedFormat, detectedSchema, datasetName, sourceMeta, rawRecords, errors, warnings };
    }
    if (formatHint === 'jsonl') {
      return { ok: false, detectedFormat: 'jsonl', detectedSchema, datasetName, sourceMeta, rawRecords: [], errors, warnings };
    }
  }

  // Try CSV
  if (formatHint === 'csv' || (formatHint === 'auto' && lines.length >= 2 && lines[0].includes(',') && /^(id|input|prompt|text|question)/i.test(lines[0]))) {
    const csvRows = parseCSV(text);
    if (csvRows.length > 0) {
      detectedFormat = 'csv';
      detectedSchema = 'csv-table';
      rawRecords = csvRows;
      return { ok: true, detectedFormat, detectedSchema, datasetName, sourceMeta, rawRecords, errors, warnings };
    }
  }

  // Fallback: Plain text / Document lines or paragraphs
  detectedFormat = 'txt';
  detectedSchema = 'plain-text-corpus';
  const chunks = text.includes('\n\n')
    ? text.split(/\n{2,}/).map((s) => s.trim()).filter(Boolean)
    : lines;
  rawRecords = chunks.map((line, idx) => ({
    id: `txt_${idx + 1}`,
    input: line,
    task_type: opts.defaultTaskType ?? 'reading_writing',
    domain: opts.defaultDomain ?? 'reading_writing',
  }));
  warnings.push(`Parsed ${rawRecords.length} plain-text segments from TXT input.`);
  return { ok: rawRecords.length > 0, detectedFormat, detectedSchema, datasetName, sourceMeta, rawRecords, errors, warnings };
}

/**
 * Validates, normalizes, deduplicates, checks conflicts, and counts tokens using the model tokenizer.
 */
export function validateAndNormalizeRecords(rawRecords, tokenizer = null, opts = {}) {
  const validExamples = [];
  const rejectedExamples = [];
  const seenNormalized = new Map();
  const conflicts = [];
  let duplicatesRemoved = 0;

  for (let i = 0; i < rawRecords.length; i++) {
    const rec = rawRecords[i];
    if (!rec || typeof rec !== 'object') {
      rejectedExamples.push({ index: i, reason: 'Record is not an object', raw: rec });
      continue;
    }

    const inputRaw = rec.input ?? rec.prompt ?? rec.question ?? rec.text ?? '';
    const input = String(inputRaw).trim();
    if (!input || input.length < 2) {
      rejectedExamples.push({ index: i, id: rec.id ?? `row_${i + 1}`, reason: 'Missing or too short "input" field (incomplete sample rejected).', raw: rec });
      continue;
    }

    const target = rec.target !== undefined ? String(rec.target).trim()
      : rec.expectedAnswer !== undefined ? String(rec.expectedAnswer).trim()
      : rec.expectedCompletion !== undefined ? String(rec.expectedCompletion).trim()
      : rec.answer !== undefined ? String(rec.answer).trim()
      : '';

    const context = rec.context !== undefined ? String(rec.context).trim() : '';
    const { task_type, domain } = inferDomainAndTask({
      ...rec,
      task_type: rec.task_type ?? opts.defaultTaskType,
      domain: rec.domain ?? rec.category ?? opts.defaultDomain,
    });
    const language = rec.language && ['en', 'fa', 'mixed'].includes(rec.language)
      ? rec.language
      : detectLanguageSimple(`${input} ${context} ${target}`);

    const normKey = `${normalizeForComparison(input)}||${normalizeForComparison(context)}`;
    const prev = seenNormalized.get(normKey);
    if (prev) {
      if (target && prev.target && normalizeForComparison(target) !== normalizeForComparison(prev.target)) {
        conflicts.push({
          idA: prev.id,
          idB: rec.id ?? `row_${i + 1}`,
          input: input.slice(0, 80),
          targetA: prev.target,
          targetB: target,
        });
      }
      duplicatesRemoved++;
      continue;
    }

    const tokenCount = tokenizer
      ? tokenizer.countTokens(`${input} ${context} ${target}`.trim())
      : Math.ceil(`${input} ${context} ${target}`.trim().split(/\s+/).length * 1.4);

    const normalized = {
      id: String(rec.id ?? `ex_${Date.now()}_${i + 1}`),
      task_type,
      domain,
      category: rec.category ?? domain,
      language,
      difficulty: Number.isFinite(Number(rec.difficulty)) ? Math.max(1, Math.min(5, Number(rec.difficulty))) : 2,
      input,
      context,
      target,
      expectedCompletion: rec.expectedCompletion ?? (target ? target.split(/\s+/).slice(-1)[0] : undefined),
      solution_steps: Array.isArray(rec.solution_steps) ? rec.solution_steps.map(String) : [],
      verification: rec.verification && typeof rec.verification === 'object'
        ? {
            method: rec.verification.method ?? 'rule_based',
            expected_result: rec.verification.expected_result ?? null,
            unit: rec.verification.unit ?? null,
            source: rec.verification.source ?? null,
            date: rec.verification.date ?? null,
            expected_valid: rec.verification.expected_valid,
            tests: rec.verification.tests ?? null,
          }
        : { method: 'rule_based', expected_result: target || null },
      source: rec.source && typeof rec.source === 'object'
        ? { dataset: rec.source.dataset ?? opts.datasetName ?? 'custom_dataset', license: rec.source.license ?? 'unknown', doc_id: rec.source.doc_id }
        : { dataset: opts.datasetName ?? 'custom_dataset', license: opts.license ?? 'unknown' },
      relations: Array.isArray(rec.relations) ? rec.relations : undefined,
      pairText: rec.pairText,
      pairSimilarity: rec.pairSimilarity,
      ambiguitySense: rec.ambiguitySense,
      label: rec.label,
      group_id: rec.group_id ?? null,
      split: rec.split === 'val' || rec.split === 'validation' ? 'val' : rec.split === 'test' ? 'test' : rec.split === 'train' ? 'train' : 'auto',
      tokenCount,
    };

    seenNormalized.set(normKey, normalized);
    validExamples.push(normalized);
  }

  return {
    validExamples,
    rejectedExamples,
    duplicatesRemoved,
    conflicts,
    totalTokens: validExamples.reduce((acc, e) => acc + e.tokenCount, 0),
  };
}

/**
 * Group-aware Train/Val/Test splitter preventing near-duplicate & template leakage.
 */
export function assignLeakageSafeSplits(examples, ratios = { train: 0.7, val: 0.15, test: 0.15 }) {
  const train = [], val = [], test = [];
  const autoGroups = new Map();

  for (const ex of examples) {
    if (ex.split === 'train') train.push(ex);
    else if (ex.split === 'val') val.push(ex);
    else if (ex.split === 'test') test.push(ex);
    else {
      const gKey = computeGroupSignature(ex);
      if (!autoGroups.has(gKey)) autoGroups.set(gKey, []);
      autoGroups.get(gKey).push(ex);
    }
  }

  // Deterministic sort by group size descending, then allocate whole groups
  const groups = Array.from(autoGroups.entries()).sort((a, b) => b[1].length - a[1].length || a[0].localeCompare(b[0]));
  const totalAuto = groups.reduce((acc, [, list]) => acc + list.length, 0);
  const targetVal = Math.max(totalAuto >= 4 ? 1 : 0, Math.round(totalAuto * ratios.val));
  const targetTest = Math.max(totalAuto >= 5 ? 1 : 0, Math.round(totalAuto * ratios.test));

  let autoValCount = 0, autoTestCount = 0;
  for (let i = 0; i < groups.length; i++) {
    const [, items] = groups[i];
    if (autoTestCount < targetTest && (i % 5 === 4 || groups.length - i <= 2)) {
      for (const it of items) {
        it.split = 'test';
        test.push(it);
        autoTestCount++;
      }
    } else if (autoValCount < targetVal && (i % 4 === 3 || groups.length - i <= 3)) {
      for (const it of items) {
        it.split = 'val';
        val.push(it);
        autoValCount++;
      }
    } else {
      for (const it of items) {
        it.split = 'train';
        train.push(it);
      }
    }
  }

  return { train, val, test };
}

// ---- Curated Multi-Domain Seed Datasets (Baseline Starter Benchmarks) ----
export const CURATED_SEED_DATASETS = [
  {
    id: 'seed_lang_en_fa',
    name: 'Curated Seed: Bilingual Language & Ambiguity (EN/FA)',
    domain: 'general_concept',
    task_type: 'language_understanding',
    source: { dataset: 'ycca_v55_curated_seed', license: 'CC-BY-4.0' },
    isBaselineSeed: true,
    examples: [
      { id: 'sl_tr_1', split: 'train', language: 'en', task_type: 'language_understanding', domain: 'nature_animals', input: 'A bird can fly across the bright sky.', target: 'Birds are animals capable of flight.', pairText: 'پرنده می‌تواند در آسمان روشن پرواز کند.', pairSimilarity: 1, relations: [{ source: 'bird', relation: 'is_a', target: 'animal', label: true }] },
      { id: 'sl_tr_2', split: 'train', language: 'fa', task_type: 'language_understanding', domain: 'nature_animals', input: 'ماهی در آب عمیق اقیانوس شنا می‌کند.', target: 'ماهی جانوری است که در آب زندگی می‌کند.', pairText: 'A fish swims in deep ocean water.', pairSimilarity: 1, relations: [{ source: 'ماهی', relation: 'located_at', target: 'اقیانوس', label: true }] },
      { id: 'sl_tr_3', split: 'train', language: 'en', task_type: 'language_understanding', domain: 'science_physics', input: 'Gravity pulls planets into orbits around stars.', target: 'Gravitational force keeps planets orbiting stars.', pairText: 'جاذبه سیاره‌ها را در مدار به دور ستارگان نگه می‌دارد.', pairSimilarity: 1, relations: [{ source: 'gravity', relation: 'causes', target: 'orbit', label: true }] },
      { id: 'sl_tr_4', split: 'train', language: 'fa', task_type: 'language_understanding', domain: 'finance_institution', input: 'حساب بانکی پس‌انداز برای نگهداری پول استفاده می‌شود.', target: 'بانک مؤسسه مالی نگهداری سپرده است.', ambiguitySense: 'bank_finance', pairText: 'The river bank was muddy after heavy rain.', pairSimilarity: -0.6 },
      { id: 'sl_tr_5', split: 'train', language: 'en', task_type: 'language_understanding', domain: 'computing_ai', input: 'Neural networks learn patterns from labeled training examples.', target: 'Models optimize weights using training gradients.', pairText: 'شبکه‌های عصبی الگوها را از داده‌های آموزشی یاد می‌گیرند.', pairSimilarity: 1 },
      { id: 'sl_tr_6', split: 'train', language: 'fa', task_type: 'language_understanding', domain: 'food_material', input: 'شیر تازه درون لیوان شیشه‌ای ریخته شد.', target: 'شیر در این جمله به معنی نوشیدنی لبنی است.', ambiguitySense: 'milk_drink', pairText: 'شیر جنگل با غرش بلند در دشت دوید.', pairSimilarity: -0.5 },
      { id: 'sl_va_1', split: 'val', language: 'en', task_type: 'language_understanding', domain: 'nature_animals', input: 'Eagles glide silently above mountain ridges.', target: 'Eagles fly high over mountains.', pairText: 'عقاب‌ها بر فراز قله‌های کوه پرواز می‌کنند.', pairSimilarity: 1 },
      { id: 'sl_va_2', split: 'val', language: 'fa', task_type: 'language_understanding', domain: 'computing_ai', input: 'الگوریتم بهینه‌سازی خطای مدل را کاهش می‌دهد.', target: 'بهینه‌سازی وزن‌ها باعث کاهش خطا می‌شود.', pairText: 'Optimization algorithms reduce model loss.', pairSimilarity: 1 },
      { id: 'sl_te_1', split: 'test', language: 'en', task_type: 'language_understanding', domain: 'science_physics', input: 'Sunlight warms ocean currents and drives weather.', target: 'Solar energy drives atmospheric weather.', pairText: 'نور خورشید جریان‌های اقیانوسی را گرم می‌کند.', pairSimilarity: 1 },
      { id: 'sl_te_2', split: 'test', language: 'fa', task_type: 'language_understanding', domain: 'finance_institution', input: 'مشتری چک بانکی خود را در شعبه نقد کرد.', target: 'در این بافت، بانک نهاد مالی است.', ambiguitySense: 'bank_finance' },
    ],
  },
  {
    id: 'seed_math_reasoning',
    name: 'Curated Seed: Mathematics & Symbolic Reasoning (EN/FA)',
    domain: 'mathematics',
    task_type: 'math_reasoning',
    source: { dataset: 'ycca_v55_curated_seed', license: 'CC-BY-4.0' },
    isBaselineSeed: true,
    examples: [
      { id: 'sm_tr_1', split: 'train', language: 'en', task_type: 'math_reasoning', sub_task: 'arithmetic', domain: 'mathematics', difficulty: 1, input: 'Calculate: 18 * 7 + 14', target: '140', solution_steps: ['18 * 7 = 126', '126 + 14 = 140'], verification: { method: 'numeric_or_rule_based', expected_result: 140 } },
      { id: 'sm_tr_2', split: 'train', language: 'fa', task_type: 'math_reasoning', sub_task: 'algebra', domain: 'mathematics', difficulty: 2, input: 'معادله خطی را حل کن: 3x + 9 = 24', target: '5', solution_steps: ['3x = 24 - 9 = 15', 'x = 15 / 3 = 5'], verification: { method: 'numeric_or_rule_based', expected_result: 5 } },
      { id: 'sm_tr_3', split: 'train', language: 'en', task_type: 'math_reasoning', sub_task: 'geometry', domain: 'mathematics', difficulty: 2, input: 'Find the area of a triangle with base 12 and height 9.', target: '54', solution_steps: ['Area = 0.5 * 12 * 9 = 54'], verification: { method: 'numeric_or_rule_based', expected_result: 54 } },
      { id: 'sm_tr_4', split: 'train', language: 'fa', task_type: 'math_reasoning', sub_task: 'probability_stats', domain: 'mathematics', difficulty: 2, input: 'احتمال آمدن عدد زوج در پرتاب یک تاس سالم چقدر است؟', target: '0.5', solution_steps: ['3 حالت زوج از 6 حالت کل = 0.5'], verification: { method: 'numeric_or_rule_based', expected_result: 0.5 } },
      { id: 'sm_va_1', split: 'val', language: 'en', task_type: 'math_reasoning', sub_task: 'algebra', domain: 'mathematics', difficulty: 2, input: 'Solve for x: 4x - 12 = 20', target: '8', solution_steps: ['4x = 32', 'x = 8'], verification: { method: 'numeric_or_rule_based', expected_result: 8 } },
      { id: 'sm_te_1', split: 'test', language: 'en', task_type: 'math_reasoning', sub_task: 'arithmetic', domain: 'mathematics', difficulty: 2, input: 'Compute: (45 - 9) / 6 + 11', target: '17', solution_steps: ['45 - 9 = 36', '36 / 6 = 6', '6 + 11 = 17'], verification: { method: 'numeric_or_rule_based', expected_result: 17 } },
      { id: 'sm_te_2', split: 'test', language: 'fa', task_type: 'math_reasoning', sub_task: 'algebra', domain: 'mathematics', difficulty: 2, input: 'معادله را حل کن: 5x + 10 = 45', target: '7', solution_steps: ['5x = 35', 'x = 7'], verification: { method: 'numeric_or_rule_based', expected_result: 7 } },
    ],
  },
  {
    id: 'seed_astronomy_space',
    name: 'Curated Seed: Astronomy & Space Sciences (EN/FA)',
    domain: 'astronomy_space',
    task_type: 'astronomy_space',
    source: { dataset: 'ycca_v55_curated_seed', license: 'CC-BY-4.0' },
    isBaselineSeed: true,
    examples: [
      { id: 'sa_tr_1', split: 'train', language: 'en', task_type: 'astronomy_space', sub_task: 'solar_system', domain: 'astronomy_space', difficulty: 1, input: 'Earth orbits the Sun at an average distance of 1 AU (149597870.7 km). How long does light take from Sun to Earth at 299792.458 km/s?', target: '499 s', verification: { method: 'numeric_with_unit', expected_result: 499, unit: 's', source: 'IAU 2012 Resolution B2', date: '2012-08-31' } },
      { id: 'sa_tr_2', split: 'train', language: 'fa', task_type: 'astronomy_space', sub_task: 'stars_galaxies', domain: 'astronomy_space', difficulty: 2, input: 'نزدیک‌ترین ستاره به منظومه شمسی پس از خورشید چیست و فاصله آن تقریباً چند سال نوری است؟', target: 'پروکسیما قنطورس در فاصله حدود 4.24 سال نوری', verification: { method: 'rule_based', expected_result: '4.24', unit: 'ly', source: 'Gaia DR3', date: '2022-06-13' } },
      { id: 'sa_tr_3', split: 'train', language: 'en', task_type: 'astronomy_space', sub_task: 'astrophysics', domain: 'astronomy_space', difficulty: 2, input: 'Convert 1 parsec to light-years.', target: '3.26156 ly', verification: { method: 'numeric_with_unit', expected_result: 3.26156, unit: 'ly', source: 'IAU Definition', date: '2015' } },
      { id: 'sa_va_1', split: 'val', language: 'en', task_type: 'astronomy_space', sub_task: 'cosmology', domain: 'astronomy_space', difficulty: 3, input: 'Does redshift of distant galaxies indicate expansion of space, and is H0 still under observational tension?', target: 'Yes; cosmological redshift supports metric expansion, while Hubble constant measurements show tension.', verification: { method: 'epistemic_check', source: 'Planck / SH0ES', date: '2024' } },
      { id: 'sa_te_1', split: 'test', language: 'en', task_type: 'astronomy_space', sub_task: 'solar_system', domain: 'astronomy_space', difficulty: 2, input: 'Mars orbits at ~1.524 AU from the Sun. By Kepler third law P^2 = a^3, what is its orbital period in Earth years?', target: '1.88 yr', verification: { method: 'numeric_with_unit', expected_result: 1.881, unit: 'yr', source: 'Keplerian Orbital Mechanics', date: 'static' } },
      { id: 'sa_te_2', split: 'test', language: 'fa', task_type: 'astronomy_space', sub_task: 'observational_data', domain: 'astronomy_space', difficulty: 2, input: 'در یک رصدخانه، فرضیه وجود سیاره فراخورشیدی با افت منظم نور ستاره آزمون می‌شود. این داده از چه روشی است؟', target: 'روش گذر (Transit photometry) با عدم قطعیت رصدی و نیاز به تایید طیف‌سنجی سرعت شعاعی.', verification: { method: 'epistemic_check', source: 'Exoplanet Transit Method', date: 'static' } },
    ],
  },
  {
    id: 'seed_programming_software',
    name: 'Curated Seed: Programming & Debugging (Python/JS/HTML)',
    domain: 'programming_software',
    task_type: 'programming_software',
    source: { dataset: 'ycca_v55_curated_seed', license: 'CC-BY-4.0' },
    isBaselineSeed: true,
    examples: [
      { id: 'sp_tr_1', split: 'train', language: 'en', task_type: 'programming_software', sub_task: 'javascript', domain: 'programming_software', difficulty: 2, input: 'Write a JavaScript function sumEven(arr) that returns the sum of even integers.', target: 'function sumEven(arr) { return arr.filter(n => n % 2 === 0).reduce((a, b) => a + b, 0); }', verification: { method: 'js_sandbox', tests: [{ call: 'sumEven([1,2,3,4,6])', expected: 12 }, { call: 'sumEven([1,3,5])', expected: 0 }] } },
      { id: 'sp_tr_2', split: 'train', language: 'en', task_type: 'programming_software', sub_task: 'debugging', domain: 'programming_software', difficulty: 2, input: 'Find the bug in JS: function avg(nums) { return nums.reduce((a,b)=>a+b,0) / nums.length; } when nums is empty.', target: 'Division by zero returns NaN for empty array; guard with if (!nums.length) return 0.', verification: { method: 'static_or_js', expected_valid: true } },
      { id: 'sp_tr_3', split: 'train', language: 'fa', task_type: 'programming_software', sub_task: 'python', domain: 'programming_software', difficulty: 2, input: 'در پایتون پیچیدگی زمانی جستجوی دودویی (Binary Search) روی آرایه مرتب با طول n چیست؟', target: 'O(log n)', verification: { method: 'static_analysis', expected_result: 'O(log n)' } },
      { id: 'sp_va_1', split: 'val', language: 'en', task_type: 'programming_software', sub_task: 'javascript', domain: 'programming_software', difficulty: 2, input: 'Write a JS function reverseStr(s) that reverses a string.', target: 'function reverseStr(s) { return Array.from(s).reverse().join(""); }', verification: { method: 'js_sandbox', tests: [{ call: 'reverseStr("ycca")', expected: 'accy' }] } },
      { id: 'sp_te_1', split: 'test', language: 'en', task_type: 'programming_software', sub_task: 'javascript', domain: 'programming_software', difficulty: 2, input: 'Write a JS function factorial(n) for n >= 0.', target: 'function factorial(n) { if (n <= 1) return 1; let r = 1; for (let i = 2; i <= n; i++) r *= i; return r; }', verification: { method: 'js_sandbox', tests: [{ call: 'factorial(5)', expected: 120 }, { call: 'factorial(0)', expected: 1 }] } },
      { id: 'sp_te_2', split: 'test', language: 'fa', task_type: 'programming_software', sub_task: 'debugging', domain: 'programming_software', difficulty: 2, input: 'خطای نحوی این کد جاوااسکریپت را تشخیص بده: function add(a, b { return a + b; }', target: 'پرانتز بسته ) در تعریف پارامترهای تابع جا افتاده است.', verification: { method: 'static_analysis', expected_valid: false } },
    ],
  },
  {
    id: 'seed_reading_writing',
    name: 'Curated Seed: Reading, Grounded QA & Translation (EN/FA)',
    domain: 'reading_writing',
    task_type: 'reading_writing',
    source: { dataset: 'ycca_v55_curated_seed', license: 'CC-BY-4.0' },
    isBaselineSeed: true,
    examples: [
      { id: 'sr_tr_1', split: 'train', language: 'en', task_type: 'reading_writing', sub_task: 'document_qa', domain: 'reading_writing', difficulty: 2, context: 'The James Webb Space Telescope (JWST) launched on December 25, 2021 and observes primarily in the infrared spectrum from the Sun-Earth L2 Lagrange point.', input: 'Where does JWST observe from according to the document?', target: 'Sun-Earth L2 Lagrange point', verification: { method: 'grounding_check', expected_result: 'L2' } },
      { id: 'sr_tr_2', split: 'train', language: 'fa', task_type: 'reading_writing', sub_task: 'translation_en_fa', domain: 'reading_writing', difficulty: 2, context: 'Reproducible experiments require fixed test sets and deterministic seeds.', input: 'Translate to Persian accurately: Reproducible experiments require fixed test sets.', target: 'آزمایش‌های تکرارپذیر به مجموعه تست ثابت نیاز دارند.', pairText: 'Reproducible experiments require fixed test sets.', pairSimilarity: 1 },
      { id: 'sr_va_1', split: 'val', language: 'en', task_type: 'reading_writing', sub_task: 'grounded_check', domain: 'reading_writing', difficulty: 3, context: 'Mercury has no substantial atmosphere and experiences extreme temperature swings between day and night.', input: 'What is the capital city of Mercury according to the text?', target: 'Not present in the document (no capital city is mentioned).', verification: { method: 'grounding_check', expect_absent: true } },
      { id: 'sr_te_1', split: 'test', language: 'en', task_type: 'reading_writing', sub_task: 'document_qa', domain: 'reading_writing', difficulty: 2, context: 'In YCCA v5.5, Experience Memory stores trace records in IndexedDB while Experience-to-Training converts verified records into parameter updates.', input: 'What converts verified records into parameter updates?', target: 'Experience-to-Training', verification: { method: 'grounding_check', expected_result: 'Experience-to-Training' } },
      { id: 'sr_te_2', split: 'test', language: 'fa', task_type: 'reading_writing', sub_task: 'grounded_check', domain: 'reading_writing', difficulty: 3, context: 'مریخ دارای دو قمر کوچک به نام‌های فوبوس و دیموس است.', input: 'بر اساس متن، دمای دقیق هسته مریخ چقدر است؟', target: 'این اطلاعات در متن وجود ندارد.', verification: { method: 'grounding_check', expect_absent: true } },
    ],
  },
];

// ---- Persistent Multi-Dataset Catalog (IndexedDB + Memory Fallback) ----
const DS_DB_NAME = 'ycca-nlc-v55-datasets';
const DS_STORE = 'datasets';

export class UniversalDatasetManager {
  constructor() {
    this.datasets = new Map(); // id -> DatasetRecord
    this.activeDatasetId = 'all_merged';
    this.db = null;
    this.initCuratedSeeds();
  }

  initCuratedSeeds() {
    for (const seed of CURATED_SEED_DATASETS) {
      const valRes = validateAndNormalizeRecords(seed.examples, null, {
        datasetName: seed.name,
        license: seed.source.license,
      });
      const splits = assignLeakageSafeSplits(valRes.validExamples);
      this.datasets.set(seed.id, {
        id: seed.id,
        name: seed.name,
        version: 1,
        schemaVersion: DATASET_SCHEMA_V55,
        isBaselineSeed: true,
        source: seed.source,
        domain: seed.domain,
        task_type: seed.task_type,
        fingerprint: `seed-${seed.id}-v1`,
        examples: [...splits.train, ...splits.val, ...splits.test],
        rejectedCount: valRes.rejectedExamples.length,
        duplicatesRemoved: valRes.duplicatesRemoved,
        conflicts: valRes.conflicts,
        history: [],
        createdAt: Date.now(),
        updatedAt: Date.now(),
      });
    }
  }

  async openDB() {
    if (typeof indexedDB === 'undefined') return null;
    if (this.db) return this.db;
    return new Promise((resolve) => {
      try {
        const req = indexedDB.open(DS_DB_NAME, 1);
        req.onupgradeneeded = () => {
          if (!req.result.objectStoreNames.contains(DS_STORE)) {
            req.result.createObjectStore(DS_STORE, { keyPath: 'id' });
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
    if (!db) return this.listDatasets();
    return new Promise((resolve) => {
      try {
        const tx = db.transaction(DS_STORE, 'readonly').objectStore(DS_STORE).getAll();
        tx.onsuccess = () => {
          for (const rec of tx.result ?? []) {
            if (rec && rec.id) this.datasets.set(rec.id, rec);
          }
          resolve(this.listDatasets());
        };
        tx.onerror = () => resolve(this.listDatasets());
      } catch {
        resolve(this.listDatasets());
      }
    });
  }

  async persistDataset(record) {
    const db = await this.openDB();
    if (!db) return;
    return new Promise((resolve) => {
      try {
        const tx = db.transaction(DS_STORE, 'readwrite').objectStore(DS_STORE).put(record);
        tx.oncomplete = () => resolve(true);
        tx.onerror = () => resolve(false);
      } catch {
        resolve(false);
      }
    });
  }

  async previewImport(rawText, tokenizer = null, opts = {}) {
    const parsed = parseDatasetInput(rawText, opts);
    if (!parsed.ok) {
      return { ...parsed, validExamples: [], rejectedExamples: [], duplicatesRemoved: 0, conflicts: [], totalTokens: 0, splitPreview: { train: 0, val: 0, test: 0 } };
    }
    const validated = validateAndNormalizeRecords(parsed.rawRecords, tokenizer, {
      defaultTaskType: opts.defaultTaskType,
      defaultDomain: opts.defaultDomain,
      datasetName: opts.name ?? parsed.datasetName,
      license: opts.license ?? parsed.sourceMeta?.license,
    });
    const splitPreviewObj = assignLeakageSafeSplits(
      validated.validExamples.map((e) => ({ ...e })),
      opts.ratios ?? { train: 0.7, val: 0.15, test: 0.15 }
    );
    return {
      ...parsed,
      ...validated,
      splitPreview: {
        train: splitPreviewObj.train.length,
        val: splitPreviewObj.val.length,
        test: splitPreviewObj.test.length,
      },
    };
  }

  /**
   * Commits a parsed & validated dataset into the catalog WITHOUT overwriting existing datasets.
   * Supports appending to an existing dataset ID (bumping version + saving rollback snapshot) or creating a new one.
   */
  async saveImportedDataset(rawText, tokenizer = null, opts = {}) {
    const preview = await this.previewImport(rawText, tokenizer, opts);
    if (!preview.ok || preview.validExamples.length === 0) {
      return {
        saved: false,
        errors: preview.errors.length > 0 ? preview.errors : ['No valid examples survived validation.'],
        preview,
      };
    }

    const splits = assignLeakageSafeSplits(preview.validExamples, opts.ratios ?? { train: 0.7, val: 0.15, test: 0.15 });
    const mergedExamples = [...splits.train, ...splits.val, ...splits.test];

    const targetId = opts.targetDatasetId && this.datasets.has(opts.targetDatasetId)
      ? opts.targetDatasetId
      : `ds_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 6)}`;

    const existing = this.datasets.get(targetId);
    let finalExamples = mergedExamples;
    let version = 1;
    const history = existing ? [...(existing.history ?? [])] : [];

    if (existing) {
      // Save rollback snapshot before appending
      history.push({
        version: existing.version,
        fingerprint: existing.fingerprint,
        timestamp: existing.updatedAt,
        exampleCount: existing.examples.length,
        examples: existing.examples.map((e) => ({ ...e })),
      });
      if (history.length > 8) history.shift();
      version = existing.version + 1;

      const existingKeys = new Set(existing.examples.map((e) => normalizeForComparison(e.input)));
      const nonDupNew = mergedExamples.filter((e) => !existingKeys.has(normalizeForComparison(e.input)));
      finalExamples = [...existing.examples, ...nonDupNew];
    }

    const fingerprint = await computeSha256Fingerprint({
      name: opts.name ?? existing?.name ?? preview.datasetName,
      version,
      examples: finalExamples.map((e) => ({ id: e.id, input: e.input, target: e.target, split: e.split })),
    });

    const record = {
      id: targetId,
      name: opts.name ?? existing?.name ?? preview.datasetName,
      version,
      schemaVersion: DATASET_SCHEMA_V55,
      isBaselineSeed: false,
      source: {
        dataset: opts.sourceName ?? preview.sourceMeta?.dataset ?? 'user_import',
        license: opts.license ?? preview.sourceMeta?.license ?? 'unknown',
      },
      domain: opts.defaultDomain ?? existing?.domain ?? finalExamples[0]?.domain ?? 'general_concept',
      task_type: opts.defaultTaskType ?? existing?.task_type ?? finalExamples[0]?.task_type ?? 'language_understanding',
      fingerprint,
      examples: finalExamples,
      rejectedCount: preview.rejectedExamples.length,
      duplicatesRemoved: preview.duplicatesRemoved,
      conflicts: preview.conflicts,
      history,
      createdAt: existing?.createdAt ?? Date.now(),
      updatedAt: Date.now(),
    };

    this.datasets.set(record.id, record);
    await this.persistDataset(record);
    this.activeDatasetId = record.id;

    return { saved: true, dataset: record, preview };
  }

  /**
   * Backward-compatible method for v5.x callers (`ingestDataset(jsonObj, targetSplit)`).
   */
  ingestDataset(jsonObj, targetSplit = 'train') {
    if (!jsonObj || !Array.isArray(jsonObj.examples)) {
      return { valid: false, exampleCount: 0, errors: ['Missing examples array'] };
    }
    const existingTestSet = new Set(this.getSplits().test.map((e) => normalizeForComparison(e.input)));
    const valid = [];
    for (const ex of jsonObj.examples) {
      if (!ex?.input) continue;
      if (targetSplit !== 'test' && existingTestSet.has(normalizeForComparison(ex.input))) {
        continue; // anti-leakage block
      }
      valid.push({ ...ex, split: targetSplit === 'validation' ? 'val' : targetSplit });
    }
    if (valid.length === 0) {
      return { valid: false, exampleCount: 0, errors: ['Rejected: all examples leaked test split or lacked input.'] };
    }
    const id = `legacy_${targetSplit}_${Date.now()}`;
    const norm = validateAndNormalizeRecords(valid, null, { datasetName: jsonObj.name ?? id });
    this.datasets.set(id, {
      id,
      name: jsonObj.name ?? id,
      version: 1,
      schemaVersion: DATASET_SCHEMA_V55,
      isBaselineSeed: false,
      source: { dataset: jsonObj.name ?? id, license: 'unknown' },
      domain: norm.validExamples[0]?.domain ?? 'general_concept',
      task_type: norm.validExamples[0]?.task_type ?? 'language_understanding',
      fingerprint: `legacy-${id}`,
      examples: norm.validExamples,
      rejectedCount: norm.rejectedExamples.length,
      duplicatesRemoved: norm.duplicatesRemoved,
      conflicts: norm.conflicts,
      history: [],
      createdAt: Date.now(),
      updatedAt: Date.now(),
    });
    return { valid: true, exampleCount: norm.validExamples.length, errors: [] };
  }

  async addOrUpdateSample(datasetId, sample) {
    const ds = this.datasets.get(datasetId);
    if (!ds) throw new Error(`Dataset ${datasetId} not found.`);
    const validated = validateAndNormalizeRecords([sample], null, { datasetName: ds.name });
    if (validated.validExamples.length === 0) {
      throw new Error(validated.rejectedExamples[0]?.reason ?? 'Invalid sample.');
    }
    const clean = validated.validExamples[0];
    ds.history.push({
      version: ds.version,
      fingerprint: ds.fingerprint,
      timestamp: ds.updatedAt,
      exampleCount: ds.examples.length,
      examples: ds.examples.map((e) => ({ ...e })),
    });
    if (ds.history.length > 8) ds.history.shift();
    ds.version += 1;
    const idx = ds.examples.findIndex((e) => e.id === clean.id);
    if (idx >= 0) ds.examples[idx] = clean;
    else ds.examples.push(clean);
    ds.updatedAt = Date.now();
    ds.fingerprint = await computeSha256Fingerprint({ name: ds.name, version: ds.version, examples: ds.examples });
    await this.persistDataset(ds);
    return ds;
  }

  async deleteSample(datasetId, sampleId) {
    const ds = this.datasets.get(datasetId);
    if (!ds) return null;
    ds.history.push({
      version: ds.version,
      fingerprint: ds.fingerprint,
      timestamp: ds.updatedAt,
      exampleCount: ds.examples.length,
      examples: ds.examples.map((e) => ({ ...e })),
    });
    if (ds.history.length > 8) ds.history.shift();
    ds.version += 1;
    ds.examples = ds.examples.filter((e) => e.id !== sampleId);
    ds.updatedAt = Date.now();
    ds.fingerprint = await computeSha256Fingerprint({ name: ds.name, version: ds.version, examples: ds.examples });
    await this.persistDataset(ds);
    return ds;
  }

  async rollbackDataset(datasetId) {
    const ds = this.datasets.get(datasetId);
    if (!ds || !ds.history || ds.history.length === 0) return null;
    const prev = ds.history.pop();
    ds.version = prev.version;
    ds.fingerprint = prev.fingerprint;
    ds.examples = prev.examples.map((e) => ({ ...e }));
    ds.updatedAt = Date.now();
    await this.persistDataset(ds);
    return ds;
  }

  async deleteDataset(datasetId) {
    const ds = this.datasets.get(datasetId);
    if (!ds || ds.isBaselineSeed) return false;
    this.datasets.delete(datasetId);
    if (this.activeDatasetId === datasetId) this.activeDatasetId = 'all_merged';
    const db = await this.openDB();
    if (db) {
      await new Promise((resolve) => {
        try {
          const tx = db.transaction(DS_STORE, 'readwrite').objectStore(DS_STORE).delete(datasetId);
          tx.oncomplete = () => resolve(true);
          tx.onerror = () => resolve(false);
        } catch {
          resolve(false);
        }
      });
    }
    return true;
  }

  listDatasets() {
    return Array.from(this.datasets.values()).map((d) => ({
      id: d.id,
      name: d.name,
      version: d.version,
      isBaselineSeed: Boolean(d.isBaselineSeed),
      domain: d.domain,
      task_type: d.task_type,
      fingerprint: d.fingerprint,
      total: d.examples.length,
      train: d.examples.filter((e) => e.split === 'train').length,
      val: d.examples.filter((e) => e.split === 'val').length,
      test: d.examples.filter((e) => e.split === 'test').length,
      historyCount: (d.history ?? []).length,
      source: d.source,
      updatedAt: d.updatedAt,
    }));
  }

  getSplits(datasetId = this.activeDatasetId, filterTaskType = 'all') {
    let pool = [];
    if (!datasetId || datasetId === 'all_merged') {
      for (const ds of this.datasets.values()) pool.push(...ds.examples);
    } else if (datasetId === 'custom_only') {
      for (const ds of this.datasets.values()) {
        if (!ds.isBaselineSeed) pool.push(...ds.examples);
      }
    } else {
      const ds = this.datasets.get(datasetId);
      if (ds) pool = [...ds.examples];
    }

    if (filterTaskType && filterTaskType !== 'all') {
      pool = pool.filter((e) => e.task_type === filterTaskType || e.domain === filterTaskType);
    }

    const train = [], val = [], test = [];
    const seenTrain = new Set();
    const seenVal = new Set();
    const seenTest = new Set();

    // Enforce strict split isolation: test > val > train priority for leakage prevention
    for (const ex of pool) {
      if (ex.split === 'test') {
        const k = normalizeForComparison(ex.input);
        if (!seenTest.has(k)) {
          seenTest.add(k);
          test.push(ex);
        }
      }
    }
    for (const ex of pool) {
      if (ex.split === 'val') {
        const k = normalizeForComparison(ex.input);
        if (!seenTest.has(k) && !seenVal.has(k)) {
          seenVal.add(k);
          val.push(ex);
        }
      }
    }
    let overlapCount = 0;
    for (const ex of pool) {
      if (ex.split === 'train') {
        const k = normalizeForComparison(ex.input);
        if (seenTest.has(k) || seenVal.has(k)) {
          overlapCount++;
          continue;
        }
        if (!seenTrain.has(k)) {
          seenTrain.add(k);
          train.push(ex);
        }
      }
    }

    return {
      train,
      val,
      test,
      leakageCheckPassed: overlapCount === 0,
      overlapCount,
    };
  }

  exportDatasetJSON(datasetId = this.activeDatasetId, splitFilter = 'all') {
    const splits = this.getSplits(datasetId);
    const items = splitFilter === 'train' ? splits.train
      : splitFilter === 'val' ? splits.val
      : splitFilter === 'test' ? splits.test
      : [...splits.train, ...splits.val, ...splits.test];
    const meta = this.datasets.get(datasetId);
    return JSON.stringify({
      schemaVersion: DATASET_SCHEMA_V55,
      name: meta?.name ?? 'YCCA NLC Export',
      version: meta?.version ?? 1,
      fingerprint: meta?.fingerprint ?? 'merged',
      exportedAt: new Date().toISOString(),
      examples: items,
    }, null, 2);
  }

  exportDatasetJSONL(datasetId = this.activeDatasetId) {
    const splits = this.getSplits(datasetId);
    return [...splits.train, ...splits.val, ...splits.test].map((e) => JSON.stringify(e)).join('\n');
  }
}
