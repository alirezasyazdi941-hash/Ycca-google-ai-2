/**
 * YCCA / NLC v5.5 — Modular Tool Interface & Domain Verification Engine
 * Includes safe AST calculator, symbolic math solver, static code analyzer,
 * isolated JS sandbox, JSON parser, document retrieval/grounding, and domain verifiers.
 * Author: Alireza Pourhossein Yazdi
 */
'use strict';

import { LongContextProcessor } from './nlc-longcontext-v55.js';

function normalizeDigits(s) {
  let out = String(s ?? '');
  const fa = '۰۱۲۳۴۵۶۷۸۹';
  const ar = '٠١٢٣٤٥٦٧٨٩';
  for (let i = 0; i < 10; i++) {
    out = out.replaceAll(fa[i], String(i)).replaceAll(ar[i], String(i));
  }
  return out.replace(/×/g, '*').replace(/÷/g, '/').replace(/−/g, '-');
}

/**
 * Safe recursive-descent arithmetic AST evaluator (no eval / no arbitrary code).
 */
export function evaluateSafeArithmetic(exprRaw) {
  const cleaned = normalizeDigits(exprRaw)
    .replace(/^[a-zA-Z\u0600-\u06FF\s:=?؟]+/, '')
    .replace(/[?؟=]+$/g, '')
    .replace(/\s+/g, '');
  if (!cleaned || !/\d/.test(cleaned)) return { ok: false, error: 'No numeric expression found.' };
  // Allow numbers, operators, parens, and safe math identifiers
  const tokens = cleaned.match(/\d+(?:\.\d+)?|sqrt|sin|cos|tan|log|abs|pi|[()+\-*/^]/gi);
  if (!tokens || tokens.join('') !== cleaned) {
    return { ok: false, error: 'Unsupported symbols in arithmetic expression.' };
  }

  let idx = 0;
  function peek() { return tokens[idx]; }
  function next() { return tokens[idx++]; }

  function primary() {
    const t = next();
    if (!t) throw new Error('Unexpected end of expression');
    const tl = t.toLowerCase();
    if (tl === 'pi') return Math.PI;
    if (['sqrt', 'sin', 'cos', 'tan', 'log', 'abs'].includes(tl)) {
      if (next() !== '(') throw new Error(`Expected '(' after ${tl}`);
      const arg = additive();
      if (next() !== ')') throw new Error(`Expected ')' after ${tl} argument`);
      if (tl === 'sqrt') {
        if (arg < 0) throw new Error('Square root of negative number');
        return Math.sqrt(arg);
      }
      if (tl === 'sin') return Math.sin(arg);
      if (tl === 'cos') return Math.cos(arg);
      if (tl === 'tan') return Math.tan(arg);
      if (tl === 'log') {
        if (arg <= 0) throw new Error('Log of non-positive number');
        return Math.log10(arg);
      }
      return Math.abs(arg);
    }
    if (t === '(') {
      const val = additive();
      if (next() !== ')') throw new Error('Unmatched parenthesis');
      return val;
    }
    if (t === '-') return -unary();
    if (t === '+') return unary();
    const num = Number(t);
    if (!Number.isFinite(num)) throw new Error(`Invalid number: ${t}`);
    return num;
  }

  function power() {
    const base = primary();
    if (peek() === '^') {
      next();
      return Math.pow(base, power());
    }
    return base;
  }

  function unary() {
    if (peek() === '-') { next(); return -unary(); }
    if (peek() === '+') { next(); return unary(); }
    return power();
  }

  function mult() {
    let v = unary();
    while (peek() === '*' || peek() === '/') {
      const op = next();
      const r = unary();
      if (op === '/' && r === 0) throw new Error('Division by zero');
      v = op === '*' ? v * r : v / r;
    }
    return v;
  }

  function additive() {
    let v = mult();
    while (peek() === '+' || peek() === '-') {
      const op = next();
      const r = mult();
      v = op === '+' ? v + r : v - r;
    }
    return v;
  }

  try {
    const value = additive();
    if (idx !== tokens.length || !Number.isFinite(value)) {
      return { ok: false, error: 'Malformed arithmetic expression.' };
    }
    const formatted = Number.isInteger(value) ? String(value) : String(Number(value.toFixed(6)));
    return { ok: true, value, formatted, expression: cleaned };
  } catch (e) {
    return { ok: false, error: e.message };
  }
}

/**
 * Symbolic / Rule-Based Math Solver (linear equations, geometry, astronomy Kepler/light-time, step verification).
 */
export function solveMathProblem(promptRaw) {
  const text = normalizeDigits(promptRaw).trim();
  const steps = [];

  // 1. Direct arithmetic expression inside prompt
  const exprMatch = text.match(/([(\-\d][\d\s+\-*/^().]{1,80}[\d)])/);
  if (!text.includes('=') && exprMatch && /[+\-*/^]/.test(exprMatch[1])) {
    const arith = evaluateSafeArithmetic(exprMatch[1]);
    if (arith.ok) {
      steps.push(`Parsed expression: ${arith.expression}`);
      steps.push(`Evaluated via AST calculator = ${arith.formatted}`);
      return { ok: true, method: 'ast_calculator', answer: arith.formatted, numericValue: arith.value, steps };
    }
  }

  // 2. Linear equation: ax + b = c (e.g., "3x + 9 = 24", "4x - 12 = 20")
  const linMatch = text.replace(/\s+/g, '').match(/([+-]?\d*\.?\d*)x([+-]\d+\.?\d*)?=([+-]?\d+\.?\d*)/i);
  if (linMatch) {
    const aStr = linMatch[1];
    const a = aStr === '' || aStr === '+' ? 1 : aStr === '-' ? -1 : Number(aStr);
    const b = linMatch[2] ? Number(linMatch[2]) : 0;
    const c = Number(linMatch[3]);
    if (a !== 0 && Number.isFinite(a) && Number.isFinite(b) && Number.isFinite(c)) {
      const rhs = c - b;
      const x = rhs / a;
      const fmt = Number.isInteger(x) ? String(x) : String(Number(x.toFixed(6)));
      steps.push(`Equation: ${a}x + (${b}) = ${c}`);
      steps.push(`Isolate x term: ${a}x = ${c} - (${b}) = ${rhs}`);
      steps.push(`Divide by ${a}: x = ${fmt}`);
      return { ok: true, method: 'linear_equation_solver', answer: fmt, numericValue: x, steps };
    }
  }

  // 3. Triangle area: base B and height H
  const triMatch = text.match(/triangle.*base\s*(\d+(?:\.\d+)?).*height\s*(\d+(?:\.\d+)?)/i);
  if (triMatch) {
    const b = Number(triMatch[1]);
    const h = Number(triMatch[2]);
    const area = 0.5 * b * h;
    steps.push(`Triangle formula: Area = 0.5 * base * height`);
    steps.push(`Area = 0.5 * ${b} * ${h} = ${area}`);
    return { ok: true, method: 'geometry_formula', answer: String(area), numericValue: area, steps };
  }

  // 4. Kepler 3rd law (P^2 = a^3) for astronomy
  const keplerMatch = text.match(/(\d+(?:\.\d+)?)\s*au\b.*(period|year|kepler)/i);
  if (keplerMatch) {
    const a = Number(keplerMatch[1]);
    const p = Math.pow(a, 1.5);
    const fmt = p.toFixed(3);
    steps.push(`Kepler's Third Law: P^2 = a^3 => P = a^(3/2)`);
    steps.push(`P = (${a})^1.5 = ${fmt} yr`);
    return { ok: true, method: 'kepler_orbital_solver', answer: `${fmt} yr`, numericValue: Number(fmt), unit: 'yr', steps };
  }

  // 5. Light travel time: distance / c
  const lightMatch = text.match(/(\d+(?:\.\d+)?)\s*km.*(\d+(?:\.\d+)?)\s*km\/s/i);
  if (lightMatch) {
    const d = Number(lightMatch[1]);
    const c = Number(lightMatch[2]);
    if (c > 0) {
      const t = d / c;
      const fmt = t.toFixed(2);
      steps.push(`Travel time t = d / c = ${d} / ${c} = ${fmt} s`);
      return { ok: true, method: 'kinematics_solver', answer: `${fmt} s`, numericValue: Number(fmt), unit: 's', steps };
    }
  }

  return { ok: false, error: 'No matching symbolic rule; use neural reasoning or extend solver.' };
}

/**
 * Static Code Analyzer (JS / Python / HTML-CSS). Never claims execution when none occurred.
 */
export function analyzeCodeStatic(codeRaw, langHint = 'auto') {
  const code = String(codeRaw ?? '').trim();
  const isPy = langHint === 'python' || (langHint === 'auto' && /\bdef\s+\w+\s*\(|:\s*$|elif\s+|print\s*\(/m.test(code) && !/function\s+\w+\s*\(/.test(code));
  const language = isPy ? 'python' : /<[a-z]+[\s>]/i.test(code) && !/function\s+/.test(code) ? 'html' : 'javascript';
  const issues = [];

  // Bracket / paren balance check
  const pairs = { '(': ')', '[': ']', '{': '}' };
  const closeToOpen = { ')': '(', ']': '[', '}': '{' };
  const stack = [];
  let inStr = null;
  for (let i = 0; i < code.length; i++) {
    const ch = code[i];
    if (inStr) {
      if (ch === '\\') { i++; continue; }
      if (ch === inStr) inStr = null;
      continue;
    }
    if (ch === '"' || ch === "'" || ch === '`') { inStr = ch; continue; }
    if (pairs[ch]) stack.push(ch);
    else if (closeToOpen[ch]) {
      const top = stack.pop();
      if (top !== closeToOpen[ch]) {
        issues.push({ severity: 'error', message: `Mismatched delimiter '${ch}' at offset ${i}.` });
      }
    }
  }
  if (inStr) issues.push({ severity: 'error', message: `Unclosed string literal (${inStr}).` });
  if (stack.length > 0) issues.push({ severity: 'error', message: `Unclosed delimiter(s): ${stack.join(' ')}` });

  // JS real syntax parse check via Function constructor (parse only, no execution)
  if (language === 'javascript') {
    try {
      new Function(code);
    } catch (e) {
      issues.push({ severity: 'error', message: `JS SyntaxError: ${e.message}` });
    }
    if (/\/\s*[a-zA-Z_$][\w$]*\.length\b/.test(code) && !/\.length\s*(===|==|<=|<|>|!==)\s*0/.test(code)) {
      issues.push({ severity: 'warning', message: 'Potential division by zero when array.length === 0.' });
    }
  }

  // Complexity hint
  const loopMatches = code.match(/\b(for|while)\b/g) ?? [];
  const complexityHint = loopMatches.length >= 2 ? 'O(n^2) or nested iteration detected' : loopMatches.length === 1 ? 'O(n) linear loop detected' : 'O(1) constant time (no loops)';

  return {
    ok: issues.filter((i) => i.severity === 'error').length === 0,
    language,
    syntaxValid: issues.filter((i) => i.severity === 'error').length === 0,
    issues,
    complexityHint,
    executed: false,
    executionNote: language === 'python'
      ? 'Static analysis only: no Python interpreter is available in the browser.'
      : 'Static analysis completed.',
  };
}

/**
 * Isolated JavaScript Sandbox Execution (strictly JS only, with explicit test assertions).
 */
export function runJavaScriptSandbox(codeRaw, tests = []) {
  const staticCheck = analyzeCodeStatic(codeRaw, 'javascript');
  if (staticCheck.language !== 'javascript') {
    return {
      executed: false,
      passed: false,
      passedCount: 0,
      totalTests: tests.length,
      error: `Cannot execute ${staticCheck.language} in browser JS sandbox (no ${staticCheck.language} runtime available).`,
      staticCheck,
    };
  }
  if (!staticCheck.syntaxValid) {
    return {
      executed: false,
      passed: false,
      passedCount: 0,
      totalTests: tests.length,
      error: staticCheck.issues[0]?.message ?? 'Syntax error',
      staticCheck,
    };
  }

  const results = [];
  let passedCount = 0;
  try {
    for (const tc of tests) {
      const fn = new Function(`"use strict";\n${codeRaw}\nreturn (${tc.call});`);
      const actual = fn();
      const ok = JSON.stringify(actual) === JSON.stringify(tc.expected);
      if (ok) passedCount++;
      results.push({ call: tc.call, expected: tc.expected, actual, passed: ok });
    }
    return {
      executed: true,
      passed: tests.length === 0 ? true : passedCount === tests.length,
      passedCount,
      totalTests: tests.length,
      results,
      staticCheck,
    };
  } catch (e) {
    return {
      executed: true,
      passed: false,
      passedCount,
      totalTests: tests.length,
      error: `Runtime error: ${e.message}`,
      results,
      staticCheck,
    };
  }
}

export class ToolRegistry {
  constructor(model = null) {
    this.model = model;
    this.tools = new Map();
    this.registerBuiltins();
  }

  registerTool(name, description, handler) {
    this.tools.set(name, { name, description, handler });
  }

  listTools() {
    return Array.from(this.tools.values()).map((t) => ({ name: t.name, description: t.description }));
  }

  registerBuiltins() {
    this.registerTool('calculator', 'Safe AST arithmetic evaluator (EN/FA digits)', async ({ expression }) => {
      return evaluateSafeArithmetic(expression);
    });
    this.registerTool('math_solver', 'Symbolic linear/geometry/kinematics math solver', async ({ prompt }) => {
      return solveMathProblem(prompt);
    });
    this.registerTool('code_analyzer', 'Static syntax and bug analyzer for JS, Python, HTML', async ({ code, language }) => {
      return analyzeCodeStatic(code, language ?? 'auto');
    });
    this.registerTool('js_sandbox', 'Isolated JavaScript test runner (JS only)', async ({ code, tests }) => {
      return runJavaScriptSandbox(code, tests ?? []);
    });
    this.registerTool('json_parser', 'Strict JSON/JSONL syntax parser and key inspector', async ({ text }) => {
      try {
        const parsed = JSON.parse(text);
        return { ok: true, type: Array.isArray(parsed) ? 'array' : typeof parsed, keys: typeof parsed === 'object' && parsed ? Object.keys(parsed) : [], parsed };
      } catch (e) {
        return { ok: false, error: e.message };
      }
    });
    this.registerTool('document_parser', 'Long-context chunking & grounded retrieval tool', async ({ document, query }) => {
      if (!this.model) return { ok: false, error: 'Model tokenizer unavailable' };
      const proc = new LongContextProcessor(this.model.tokenizer, this.model);
      const job = proc.createJob(document, query ?? '');
      const res = await proc.processJob(job);
      return { ok: true, ...res };
    });
  }

  async invoke(name, args) {
    const tool = this.tools.get(name);
    if (!tool) {
      return { executed: false, ok: false, error: `Unknown tool: ${name}` };
    }
    const start = performance.now();
    const output = await tool.handler(args ?? {});
    return {
      executed: output?.executed !== undefined ? output.executed : true,
      toolName: name,
      durationMs: performance.now() - start,
      output,
    };
  }
}

export class VerificationEngine {
  constructor(toolRegistry) {
    this.tools = toolRegistry;
  }

  async verify({ example, modelResponse, toolInvocation = null }) {
    const skill = example?.task_type ?? 'language_understanding';
    const ver = example?.verification ?? {};
    const expectedText = String(example?.target ?? '').trim();

    // 1. Mathematics verification
    if (skill === 'math_reasoning' || ver.method === 'numeric_or_rule_based' || ver.method === 'numeric_with_unit') {
      const expectedNum = ver.expected_result !== null && ver.expected_result !== undefined
        ? Number(ver.expected_result)
        : Number(String(expectedText).match(/-?\d+(?:\.\d+)?/)?.[0]);
      const candNum = toolInvocation?.output?.numericValue !== undefined
        ? Number(toolInvocation.output.numericValue)
        : Number(String(modelResponse ?? '').match(/-?\d+(?:\.\d+)?/)?.[0]);

      const unitOk = !ver.unit || String(modelResponse ?? toolInvocation?.output?.answer ?? '').toLowerCase().includes(String(ver.unit).toLowerCase());
      if (Number.isFinite(expectedNum) && Number.isFinite(candNum)) {
        const tol = Math.max(1e-3, Math.abs(expectedNum) * 0.02);
        const passed = Math.abs(candNum - expectedNum) <= tol && unitOk;
        return {
          method: ver.method ?? 'numeric_tolerance',
          verified: passed,
          errorType: passed ? 'none' : !unitOk ? 'unit_mismatch' : 'numeric_error',
          score: passed ? 1 : 0,
          details: passed ? `Matched ${expectedNum}${ver.unit ? ' ' + ver.unit : ''}` : `Expected ${expectedNum}, got ${candNum}`,
        };
      }
    }

    // 2. Programming verification
    if (skill === 'programming_software') {
      if (ver.method === 'js_sandbox' && Array.isArray(ver.tests)) {
        const codeCandidate = toolInvocation?.output?.code ?? modelResponse ?? '';
        const sb = await this.tools.invoke('js_sandbox', { code: codeCandidate, tests: ver.tests });
        const passed = Boolean(sb.output?.passed);
        return {
          method: 'js_sandbox',
          verified: passed,
          toolExecuted: Boolean(sb.executed),
          errorType: passed ? 'none' : sb.output?.staticCheck?.syntaxValid === false ? 'syntax_error' : 'test_failure',
          score: sb.output?.totalTests > 0 ? sb.output.passedCount / sb.output.totalTests : (passed ? 1 : 0),
          details: sb.output?.error ?? `${sb.output?.passedCount ?? 0}/${sb.output?.totalTests ?? 0} JS tests passed`,
        };
      }
      const sa = analyzeCodeStatic(example?.input ?? modelResponse ?? '');
      const expectsInvalid = ver.expected_valid === false;
      const passed = expectsInvalid ? !sa.syntaxValid : sa.syntaxValid;
      return {
        method: 'static_analysis',
        verified: passed,
        toolExecuted: false,
        errorType: passed ? 'none' : 'static_mismatch',
        score: passed ? 1 : 0,
        details: sa.executionNote,
      };
    }

    // 3. Astronomy & Science epistemic / unit / source verification
    if (skill === 'astronomy_space') {
      const hasSource = Boolean(ver.source);
      const ansNorm = normalizeDigits(modelResponse).toLowerCase();
      const expNorm = normalizeDigits(expectedText).toLowerCase();
      const overlap = expNorm.split(/\s+/).filter((w) => w.length > 2 && ansNorm.includes(w)).length;
      const denom = Math.max(1, expNorm.split(/\s+/).filter((w) => w.length > 2).length);
      const score = overlap / denom;
      return {
        method: 'scientific_epistemic_check',
        verified: score >= 0.4,
        hasSource,
        errorType: score >= 0.4 ? 'none' : 'scientific_inaccuracy',
        score,
        details: `Overlap ${(score * 100).toFixed(0)}%${ver.source ? ` | Source: ${ver.source}` : ''}${ver.date ? ` (${ver.date})` : ''}`,
      };
    }

    // 4. Reading & Document grounding check
    if (skill === 'reading_writing' || ver.method === 'grounding_check') {
      const respLower = normalizeDigits(modelResponse).toLowerCase();
      if (ver.expect_absent) {
        const abstained = /not present|insufficient|not mentioned|وجود ندارد|اطلاعاتی.*نیست|نامشخص/i.test(respLower);
        return {
          method: 'absent_info_grounding',
          verified: abstained,
          errorType: abstained ? 'none' : 'hallucination_unsupported',
          score: abstained ? 1 : 0,
          details: abstained ? 'Correctly refused unsupported claim.' : 'Model failed to recognize absent information.',
        };
      }
      const targetKey = normalizeDigits(ver.expected_result ?? expectedText).toLowerCase();
      const hit = targetKey && respLower.includes(targetKey);
      return {
        method: 'grounding_check',
        verified: Boolean(hit),
        errorType: hit ? 'none' : 'ungrounded_answer',
        score: hit ? 1 : 0,
        details: hit ? 'Grounded in document evidence.' : 'Missing expected grounded answer span.',
      };
    }

    // 5. General / Language match
    if (!expectedText) {
      return { method: 'unsupervised', verified: false, errorType: 'no_ground_truth', score: 0, details: 'No target label provided.' };
    }
    const a = normalizeDigits(modelResponse).toLowerCase();
    const b = normalizeDigits(expectedText).toLowerCase();
    const exact = a === b || a.includes(b);
    return {
      method: 'text_match',
      verified: exact,
      errorType: exact ? 'none' : 'prediction_mismatch',
      score: exact ? 1 : 0,
      details: exact ? 'Matched target.' : 'Did not match target.',
    };
  }
}
