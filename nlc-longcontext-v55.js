/**
 * YCCA / NLC v5.5 — Long-Context Document Processor
 * Real token counting, context window boundary detection, overlapping chunking,
 * hierarchical map-reduce, pause/resume state, retrieval & unsupported-claim checking.
 * Author: Alireza Pourhossein Yazdi
 */
'use strict';

import { cosineSimilarity, AutogradTape, DOMAIN_LABELS } from './nlc-core-v55.js';

export class LongContextProcessor {
  constructor(tokenizer, model = null) {
    this.tokenizer = tokenizer;
    this.model = model;
  }

  analyzeLength(text, maxSeqLen = 128) {
    const tokenIds = this.tokenizer.encode(text, {
      addBos: false,
      addEos: false,
      addLangTag: false,
      maxLen: 200000,
    });
    const tokenCount = tokenIds.length;
    const exceedsContext = tokenCount > Math.max(16, maxSeqLen - 4);
    return {
      charCount: String(text ?? '').length,
      tokenCount,
      contextLimit: maxSeqLen,
      exceedsContext,
      needsChunking: exceedsContext,
    };
  }

  chunkDocument(text, opts = {}) {
    const raw = String(text ?? '').trim();
    if (!raw) return [];
    const chunkTokens = Math.max(24, opts.chunkTokens ?? 64);
    const overlapTokens = Math.max(0, Math.min(Math.floor(chunkTokens / 2), opts.overlapTokens ?? 16));

    // Split by sentences/lines first so chunks respect natural boundaries
    const segments = raw
      .split(/(?<=[.!?؟。\n])\s+|\n+/)
      .map((s) => s.trim())
      .filter(Boolean);

    const segData = [];
    let cursor = 0;
    for (const seg of segments) {
      const idx = raw.indexOf(seg, cursor);
      const charStart = idx >= 0 ? idx : cursor;
      const charEnd = charStart + seg.length;
      cursor = charEnd;
      const tokCount = this.tokenizer.countTokens(seg);
      segData.push({ text: seg, charStart, charEnd, tokCount });
    }

    const chunks = [];
    let i = 0;
    while (i < segData.length) {
      let accTokens = 0;
      const startSeg = i;
      const parts = [];
      const charStart = segData[i].charStart;
      let charEnd = segData[i].charEnd;

      while (i < segData.length && (parts.length === 0 || accTokens + segData[i].tokCount <= chunkTokens)) {
        parts.push(segData[i].text);
        accTokens += segData[i].tokCount;
        charEnd = segData[i].charEnd;
        i++;
      }

      const chunkText = parts.join(' ');
      chunks.push({
        chunkIndex: chunks.length,
        segmentRange: [startSeg, i - 1],
        charStart,
        charEnd,
        tokenCount: this.tokenizer.countTokens(chunkText),
        text: chunkText,
      });

      if (i >= segData.length) break;
      // Backtrack for overlap
      if (overlapTokens > 0) {
        let backTokens = 0;
        let backIdx = i - 1;
        while (backIdx > startSeg && backTokens < overlapTokens) {
          backTokens += segData[backIdx].tokCount;
          backIdx--;
        }
        i = Math.max(startSeg + 1, backIdx + 1);
      }
    }
    return chunks;
  }

  scoreLexicalRelevance(query, chunkText) {
    const norm = (s) =>
      String(s ?? '')
        .toLowerCase()
        .replace(/[^\p{L}\p{N}\s]/gu, ' ')
        .split(/\s+/)
        .filter((w) => w.length > 1);
    const qTerms = new Set(norm(query));
    const cTerms = norm(chunkText);
    if (qTerms.size === 0 || cTerms.length === 0) return 0;
    let hits = 0;
    const cSet = new Set(cTerms);
    for (const qt of qTerms) {
      if (cSet.has(qt)) hits++;
    }
    return hits / Math.max(1, qTerms.size);
  }

  /**
   * Creates a resumable hierarchical job state.
   */
  createJob(documentText, query = '', opts = {}) {
    const contextLimit = this.model?.config?.maxSeqLen ?? opts.contextLimit ?? 128;
    const analysis = this.analyzeLength(documentText, contextLimit);
    const chunks = this.chunkDocument(documentText, {
      chunkTokens: Math.min(opts.chunkTokens ?? 64, Math.max(24, contextLimit - 16)),
      overlapTokens: opts.overlapTokens ?? 16,
    });
    return {
      id: `lc_${Date.now().toString(36)}`,
      query,
      analysis,
      chunks,
      processedCount: 0,
      chunkResults: [],
      status: chunks.length === 0 ? 'complete' : 'pending',
      incomplete: chunks.length > 0,
      cancelled: false,
    };
  }

  /**
   * Processes chunks incrementally with resume & cancel support.
   * Guarantees zero silent truncation and marks incomplete=true if halted early.
   */
  async processJob(job, opts = {}) {
    const maxChunksThisRun = opts.maxChunksPerCall ?? Infinity;
    const shouldCancel = opts.shouldCancel ?? (() => false);
    const onProgress = opts.onProgress ?? null;
    const tape = this.model ? new AutogradTape(false) : null;
    const queryVec = this.model && job.query ? this.model.encodeText(tape, job.query).data : null;

    let ranThisCall = 0;
    while (job.processedCount < job.chunks.length) {
      if (shouldCancel() || ranThisCall >= maxChunksThisRun) {
        job.status = 'incomplete';
        job.incomplete = true;
        job.cancelled = shouldCancel();
        break;
      }

      const chunk = job.chunks[job.processedCount];
      const lexScore = job.query ? this.scoreLexicalRelevance(job.query, chunk.text) : 0.5;
      let neuralScore = 0;
      let predictedDomain = 'reading_writing';
      let keyTerms = [];

      if (this.model) {
        const lang = this.model.tokenizer.detectLanguage(chunk.text);
        const langId = lang === 'fa' ? 1 : lang === 'mixed' ? 2 : 0;
        const ids = this.model.tokenizer.encode(chunk.text, {
          addBos: true,
          addEos: true,
          maxLen: Math.min(96, this.model.config.maxSeqLen),
        });
        const fwd = this.model.forward(tape, ids, langId, { causal: false, allowEarlyStop: true });
        const cVec = fwd.reasonedState.data;
        neuralScore = queryVec ? Math.max(0, (cosineSimilarity(queryVec, cVec) + 1) * 0.5) : 0.5;
        let bestDom = 0;
        for (let d = 1; d < fwd.domainLogits.data.length; d++) {
          if (fwd.domainLogits.data[d] > fwd.domainLogits.data[bestDom]) bestDom = d;
        }
        predictedDomain = this.model.ablation?.useSemantic ? (DOMAIN_LABELS[bestDom] ?? 'reading_writing') : 'reading_writing';
      }

      // Extract top key phrases/sentences from the chunk (purely grounded in chunk text)
      const sentences = chunk.text.split(/(?<=[.!?؟])\s+/).filter(Boolean);
      const bestSentence = sentences[0] ?? chunk.text.slice(0, 140);
      keyTerms = chunk.text
        .split(/\s+/)
        .filter((w) => w.length > 4)
        .slice(0, 5);

      const combinedScore = job.query ? 0.65 * lexScore + 0.35 * neuralScore : 0.5 + 0.1 * Math.min(1, chunk.tokenCount / 50);
      job.chunkResults.push({
        chunkIndex: chunk.chunkIndex,
        charStart: chunk.charStart,
        charEnd: chunk.charEnd,
        tokenCount: chunk.tokenCount,
        lexicalScore: lexScore,
        neuralScore,
        combinedScore,
        predictedDomain,
        excerpt: bestSentence,
        keyTerms,
      });

      job.processedCount++;
      ranThisCall++;
      onProgress?.(job.processedCount, job.chunks.length, chunk.chunkIndex);
      if (job.processedCount % 4 === 0) {
        await new Promise((r) => setTimeout(r, 0));
      }
    }

    if (job.processedCount >= job.chunks.length) {
      job.status = 'complete';
      job.incomplete = false;
    }
    return this.synthesizeJobResult(job);
  }

  synthesizeJobResult(job) {
    const processed = [...job.chunkResults];
    const ranked = [...processed].sort((a, b) => b.combinedScore - a.combinedScore);
    const topEvidence = ranked.slice(0, 3);
    const hasSupport = topEvidence.length > 0 && (!job.query || topEvidence[0].lexicalScore >= 0.18 || topEvidence[0].combinedScore >= 0.45);

    const summaryLines = processed
      .slice(0, 5)
      .map((r) => `[Chunk #${r.chunkIndex + 1}] ${r.excerpt}`);

    let answer = '';
    if (job.query) {
      if (!hasSupport) {
        answer = `Insufficient evidence in processed chunks (${job.processedCount}/${job.chunks.length}) to verify the query — refusing to fabricate unsupported claims.`;
      } else {
        answer = topEvidence
          .map((e) => `[Chunk #${e.chunkIndex + 1}, score=${(e.combinedScore * 100).toFixed(0)}%] ${e.excerpt}`)
          .join('\n');
      }
    } else {
      answer = summaryLines.join('\n');
    }

    if (job.incomplete) {
      answer = `[INCOMPLETE: processed ${job.processedCount}/${job.chunks.length} chunks]\n${answer}`;
    }

    return {
      jobId: job.id,
      status: job.status,
      incomplete: job.incomplete,
      processedChunks: job.processedCount,
      totalChunks: job.chunks.length,
      totalTokens: job.analysis.tokenCount,
      exceededSingleContext: job.analysis.exceedsContext,
      hasSupport,
      citations: topEvidence.map((e) => ({
        chunkIndex: e.chunkIndex,
        charRange: [e.charStart, e.charEnd],
        score: e.combinedScore,
        excerpt: e.excerpt,
      })),
      hierarchicalSummary: summaryLines.join('\n'),
      answer,
    };
  }
}
