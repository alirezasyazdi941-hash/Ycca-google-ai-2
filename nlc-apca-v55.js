/**
 * YCCA / NLC v5.5 — Multi-Skill APCA Policy Controller
 * Preserves canonical 16-feature semantics while extending policy selection across
 * skills, tools, long-context processing, retrieval, uncertainty & real feedback learning.
 * Author: Alireza Pourhossein Yazdi
 */
'use strict';

export const APCA_STRATEGIES = [
  { id: 'direct_neural', label: 'Direct Neural Pass', cost: 1 },
  { id: 'recurrent_deep_reasoning', label: 'Recurrent Deep Reasoning', cost: 2 },
  { id: 'retrieval_and_memory', label: 'Memory & Episodic Retrieval', cost: 2 },
  { id: 'tool_assisted_verification', label: 'Tool-Assisted Verification', cost: 3 },
  { id: 'long_context_hierarchical', label: 'Long-Context Hierarchical', cost: 4 },
  { id: 'abstain_or_clarify', label: 'Abstain / Request Clarification', cost: 1 },
];

export const APCA_FEATURE_NAMES = [
  'difficulty',
  'contextLengthNorm',
  'uncertainty',
  'expectedReasoningCost',
  'pastSuccessRate',
  'errorHistoryRate',
  'verificationAvailability',
  'toolAvailability',
  'modelConfidence',
  'needForRetrieval',
  'needForComputation',
  'needForLongContext',
  'riskOfUnsupportedAnswer',
  'languageComplexity',
  'domainShiftSignal',
  'remainingBudget',
];

export class APCAController {
  constructor(config = {}) {
    this.enabled = config.enabled ?? true;
    this.useExperience = config.useExperience ?? true;
    this.useVerificationPolicy = config.useVerificationPolicy ?? true;
    this.abstainThreshold = config.abstainThreshold ?? 0.34;
    this.feedbackCount = 0;

    // Interpretable, online-updatable policy weights per strategy (16 features + bias)
    this.policyWeights = config.policyWeights ?? {
      direct_neural:                [ -0.8, -0.5, -1.2, -0.6,  0.9, -0.7, -0.2, -0.3,  1.4, -0.6, -1.2, -1.0, -0.8,  0.0, -0.5,  0.2,  0.35 ],
      recurrent_deep_reasoning:     [  1.2,  0.2,  0.5,  0.8,  0.2,  0.4,  0.3,  0.0, -0.3,  0.3,  0.2,  0.1,  0.1,  0.3,  0.4,  0.5,  0.10 ],
      retrieval_and_memory:         [  0.3,  0.6,  0.3,  0.2,  0.4,  0.3,  0.4,  0.2, -0.1,  1.8, -0.3,  0.4,  0.5,  0.2,  0.3,  0.3, -0.10 ],
      tool_assisted_verification:   [  0.5,  0.1,  0.2,  0.4,  0.3,  0.5,  1.4,  1.6, -0.2, -0.2,  2.1, -0.3,  0.4,  0.1,  0.1,  0.4, -0.15 ],
      long_context_hierarchical:    [  0.4,  2.0,  0.2,  0.6,  0.1,  0.2,  0.5,  0.8, -0.2,  1.0, -0.3,  2.4,  0.7,  0.2,  0.2,  0.3, -0.35 ],
      abstain_or_clarify:           [  0.4,  0.2,  1.9,  0.2, -0.7,  1.1, -0.5, -0.5, -1.6,  0.2, -0.4,  0.2,  1.8,  0.2,  1.2, -0.4, -0.50 ],
    };
  }

  extractFeatures({
    inferenceResult,
    example = null,
    contextText = '',
    experienceStats = null,
    toolRegistry = null,
    contextLimit = 128,
    remainingBudget = 1.0,
  }) {
    const skillId = example?.task_type ?? inferenceResult?.predictedSkill?.id ?? 'language_understanding';
    const domain = example?.domain ?? inferenceResult?.predictedCategory?.label ?? 'general_concept';
    const text = `${example?.input ?? inferenceResult?.inputText ?? ''} ${contextText}`;
    const tokenCount = (inferenceResult?.tokenCount ?? Math.ceil(text.length / 4)) + (contextText ? Math.ceil(contextText.length / 4) : 0);
    const contextLengthNorm = Math.min(1, tokenCount / Math.max(32, contextLimit * 2));
    const needForLongContext = tokenCount > contextLimit ? 1.0 : Math.max(0, (tokenCount / contextLimit) - 0.6);

    const uncertainty = inferenceResult?.uncertainty?.normalizedEntropy ?? 0.5;
    const modelConfidence = inferenceResult?.uncertainty?.confidence ?? 0.5;
    const difficulty = example?.difficulty ? (example.difficulty - 1) / 4 : Math.min(1, 0.3 + uncertainty * 0.6);

    const expTask = this.useExperience && experienceStats?.taskStats?.[skillId]
      ? experienceStats.taskStats[skillId]
      : null;
    const pastSuccessRate = expTask ? expTask.successRate : 0.5;
    const errorHistoryRate = expTask ? expTask.errorRate : 0.0;

    const needForComputation = (skillId === 'math_reasoning' || /\d+\s*[+\-*/^=]\s*\d+|solve|calculate|معادله|حساب|kepler/i.test(text)) ? 1.0 : 0.0;
    const isCode = skillId === 'programming_software' || /function\s+|def\s+|javascript|python|debug/i.test(text);
    const toolAvailability = toolRegistry ? 1.0 : 0.0;
    const verificationAvailability = this.useVerificationPolicy && (needForComputation > 0.5 || isCode || skillId === 'reading_writing' || skillId === 'astronomy_space') ? 1.0 : 0.2;
    const needForRetrieval = (skillId === 'reading_writing' || skillId === 'astronomy_space' || Boolean(contextText) || (inferenceResult?.memoryRetrievals?.length ?? 0) > 0) ? 0.85 : 0.25;
    const riskOfUnsupportedAnswer = (skillId === 'astronomy_space' || skillId === 'reading_writing' || uncertainty > 0.7) ? 0.85 : 0.3;
    const expectedReasoningCost = Math.min(1, 0.25 + difficulty * 0.45 + needForLongContext * 0.3);
    const languageComplexity = inferenceResult?.detectedLanguage === 'mixed' ? 0.8 : 0.4;
    const domainShiftSignal = uncertainty > 0.78 ? 0.8 : 0.15;

    const vector = [
      difficulty,
      contextLengthNorm,
      uncertainty,
      expectedReasoningCost,
      pastSuccessRate,
      errorHistoryRate,
      verificationAvailability,
      toolAvailability,
      modelConfidence,
      needForRetrieval,
      needForComputation,
      needForLongContext,
      riskOfUnsupportedAnswer,
      languageComplexity,
      domainShiftSignal,
      remainingBudget,
    ];

    return {
      taskType: skillId,
      domain,
      language: inferenceResult?.detectedLanguage ?? 'en',
      vector,
      named: Object.fromEntries(APCA_FEATURE_NAMES.map((n, i) => [n, vector[i]])),
    };
  }

  selectPolicy(contextArgs) {
    const features = this.extractFeatures(contextArgs);
    if (!this.enabled) {
      return {
        apcaEnabled: false,
        strategy: 'direct_neural',
        strategyLabel: 'Direct Neural Pass (APCA Disabled)',
        scores: { direct_neural: 1 },
        features,
        reasoningStepsBudget: 1,
        shouldInvokeTool: false,
        shouldChunkContext: false,
        shouldAbstain: false,
      };
    }

    const scores = {};
    let bestId = 'direct_neural';
    let bestScore = -Infinity;

    for (const strat of APCA_STRATEGIES) {
      const w = this.policyWeights[strat.id];
      let s = w[16] ?? 0;
      for (let i = 0; i < 16; i++) s += (w[i] ?? 0) * features.vector[i];

      // Hard safety gate: if long context exceeds window, strongly prioritize long_context_hierarchical
      if (strat.id === 'long_context_hierarchical' && features.named.needForLongContext < 0.5) {
        s -= 2.5;
      }
      if (strat.id === 'tool_assisted_verification' && features.named.toolAvailability < 0.5) {
        s -= 3.0;
      }
      if (strat.id === 'abstain_or_clarify' && features.named.modelConfidence > this.abstainThreshold + 0.15 && features.named.uncertainty < 0.78) {
        s -= 1.2;
      }

      scores[strat.id] = s;
      if (s > bestScore) {
        bestScore = s;
        bestId = strat.id;
      }
    }

    const stratObj = APCA_STRATEGIES.find((s) => s.id === bestId) ?? APCA_STRATEGIES[0];
    return {
      apcaEnabled: true,
      strategy: bestId,
      strategyLabel: stratObj.label,
      scores,
      features,
      reasoningStepsBudget: bestId === 'recurrent_deep_reasoning' ? 5 : bestId === 'direct_neural' ? 1 : 3,
      shouldInvokeTool: bestId === 'tool_assisted_verification' || (features.named.needForComputation > 0.7 && this.useVerificationPolicy),
      shouldChunkContext: bestId === 'long_context_hierarchical' || features.named.needForLongContext >= 1.0,
      shouldAbstain: bestId === 'abstain_or_clarify',
    };
  }

  /**
   * Real online policy-gradient / perceptron update from verification or user feedback.
   */
  updateFromFeedback({ featuresVector, chosenStrategy, reward }) {
    if (!this.enabled || !featuresVector || !this.policyWeights[chosenStrategy]) return;
    const lr = 0.08;
    const w = this.policyWeights[chosenStrategy];
    for (let i = 0; i < 16; i++) {
      w[i] = Math.max(-4, Math.min(4, w[i] + lr * reward * featuresVector[i]));
    }
    w[16] = Math.max(-2, Math.min(2, (w[16] ?? 0) + lr * reward));
    this.feedbackCount += 1;
  }

  serialize() {
    return {
      enabled: this.enabled,
      useExperience: this.useExperience,
      useVerificationPolicy: this.useVerificationPolicy,
      abstainThreshold: this.abstainThreshold,
      feedbackCount: this.feedbackCount,
      policyWeights: JSON.parse(JSON.stringify(this.policyWeights)),
    };
  }

  static deserialize(data) {
    return new APCAController(data ?? {});
  }
}
