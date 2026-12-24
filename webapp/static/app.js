(() => {
  "use strict";

  const $ = (id) => document.getElementById(id);

  const state = {
    models: [],
    examples: [],
    modes: [],
    cases: [],
    selectedCase: null,
    llmAvailable: false,
    llmProvider: null,
    llmModel: null,
    optimize: null,
    optimizedText: "",
    optimizedSourcePrompt: "",
    dryRun: null,
    activeTab: "analysis",
  };

  const el = {
    exampleSelect: $("exampleSelect"),
    pasteBtn: $("pasteBtn"),
    clearBtn: $("clearBtn"),
    prompt: $("prompt"),
    counters: $("counters"),
    tokenCounter: $("tokenCounter"),
    modelSelect: $("modelSelect"),
    modeSelect: $("modeSelect"),
    analyzeBtn: $("analyzeBtn"),
    optimizeBtn: $("optimizeBtn"),
    llmOption: $("llmOption"),
    useLlm: $("useLlm"),
    llmLabel: $("llmLabel"),
    cachedTokens: $("cachedTokens"),
    cacheWriteTokens: $("cacheWriteTokens"),
    requestsPerDay: $("requestsPerDay"),
    useFraming: $("useFraming"),
    errorBanner: $("errorBanner"),
    tabBtnAnalysis: $("tabBtnAnalysis"),
    tabBtnOptimization: $("tabBtnOptimization"),
    tabBtnTesting: $("tabBtnTesting"),
    analysisEmpty: $("analysisEmpty"),
    analysisContent: $("analysisContent"),
    mInputTokens: $("mInputTokens"),
    mInputTokensSub: $("mInputTokensSub"),
    mChars: $("mChars"),
    mInputCost: $("mInputCost"),
    mInputCostSub: $("mInputCostSub"),
    mRequestCost: $("mRequestCost"),
    mRequestCostSub: $("mRequestCostSub"),
    mTokenizerMethod: $("mTokenizerMethod"),
    mTokenizerNote: $("mTokenizerNote"),
    costDetailsWrap: $("costDetailsWrap"),
    costExplanation: $("costExplanation"),
    scoreOverall: $("scoreOverall"),
    scoreBand: $("scoreBand"),
    scoreDims: $("scoreDims"),
    weaknesses: $("weaknesses"),
    recommendations: $("recommendations"),
    claritySummary: $("claritySummary"),
    clarityChecks: $("clarityChecks"),
    clarityIssues: $("clarityIssues"),
    redundancyCount: $("redundancyCount"),
    redundancyList: $("redundancyList"),
    contradictionCount: $("contradictionCount"),
    contradictionList: $("contradictionList"),
    ambiguityCount: $("ambiguityCount"),
    ambiguityList: $("ambiguityList"),
    contextCount: $("contextCount"),
    contextList: $("contextList"),
    structureBox: $("structureBox"),
    securityCount: $("securityCount"),
    securityList: $("securityList"),
    findingsSummary: $("findingsSummary"),
    findingsList: $("findingsList"),
    optimizationEmpty: $("optimizationEmpty"),
    optimizationContent: $("optimizationContent"),
    optimizeTitle: $("optimizeTitle"),
    optimizeStatus: $("optimizeStatus"),
    copyOptimizedBtn: $("copyOptimizedBtn"),
    downloadOptimizedBtn: $("downloadOptimizedBtn"),
    useOptimizedBtn: $("useOptimizedBtn"),
    optimizeMessage: $("optimizeMessage"),
    optimizeWarn: $("optimizeWarn"),
    oBefore: $("oBefore"),
    oAfter: $("oAfter"),
    oSaved: $("oSaved"),
    oReduction: $("oReduction"),
    oCharsBefore: $("oCharsBefore"),
    oCharsAfter: $("oCharsAfter"),
    oRedundant: $("oRedundant"),
    oIssues: $("oIssues"),
    oQualityBefore: $("oQualityBefore"),
    oQualityAfter: $("oQualityAfter"),
    oQualityDelta: $("oQualityDelta"),
    originalText: $("originalText"),
    optimizedText: $("optimizedText"),
    optimizeNotes: $("optimizeNotes"),
    optimizeFootnote: $("optimizeFootnote"),
    syntheticCount: $("syntheticCount"),
    syntheticSeed: $("syntheticSeed"),
    generateSyntheticBtn: $("generateSyntheticBtn"),
    syntheticMeta: $("syntheticMeta"),
    caseSelect: $("caseSelect"),
    caseDetails: $("caseDetails"),
    caseCategory: $("caseCategory"),
    caseId: $("caseId"),
    caseBehavior: $("caseBehavior"),
    caseCriteria: $("caseCriteria"),
    caseExpected: $("caseExpected"),
    testInput: $("testInput"),
    runsSelect: $("runsSelect"),
    dryRunBtn: $("dryRunBtn"),
    dryRunHint: $("dryRunHint"),
    dryRunResults: $("dryRunResults"),
    dryRunMeta: $("dryRunMeta"),
    dryRunRecommendation: $("dryRunRecommendation"),
    dOrigIn: $("dOrigIn"),
    dOptIn: $("dOptIn"),
    dSemantic: $("dSemantic"),
    respOriginal: $("respOriginal"),
    respOriginalMeta: $("respOriginalMeta"),
    respOptimized: $("respOptimized"),
    respOptimizedMeta: $("respOptimizedMeta"),
    checkTable: $("checkTable"),
    checkNotes: $("checkNotes"),
    dryRunCaveats: $("dryRunCaveats"),
    metricsSummary: $("metricsSummary"),
    metricsNote: $("metricsNote"),
    metricsTable: $("metricsTable"),
    refreshMetricsBtn: $("refreshMetricsBtn"),
    toast: $("toast"),
  };

  // ------------------------------------------------------------ helpers

  function h(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined && text !== null) node.textContent = String(text);
    return node;
  }

  function clear(node) {
    while (node.firstChild) node.removeChild(node.firstChild);
  }

  function emptyMessage(text) {
    return h("div", "empty-inline", text);
  }

  let toastTimer = null;
  function toast(message) {
    el.toast.textContent = message;
    el.toast.hidden = false;
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => { el.toast.hidden = true; }, 2600);
  }

  async function api(path, options) {
    const res = await fetch(path, options);
    let data = null;
    try { data = await res.json(); } catch (err) { data = null; }
    if (!res.ok) {
      const detail = data && data.detail ? data.detail : `Request failed (${res.status})`;
      throw new Error(typeof detail === "string" ? detail : JSON.stringify(detail));
    }
    return data;
  }

  function formatMoney(value) {
    if (value === null || value === undefined || value === "") return "—";
    const text = String(value);
    const number = Number(text);
    if (!Number.isFinite(number)) return text;
    let normalized = text;
    if (/e/i.test(normalized)) normalized = number.toFixed(10);
    let [whole, fraction = ""] = normalized.split(".");
    fraction = fraction.replace(/0+$/, "");
    if (fraction.length < 2) fraction = fraction.padEnd(2, "0");
    return `${whole}.${fraction}`;
  }

  function numOrDash(value) {
    return value === null || value === undefined ? "—" : String(value);
  }

  function setLoading(button, loading, label) {
    button.disabled = loading;
    const labelNode = button.querySelector(".btn-label");
    if (!labelNode) return;
    if (loading) {
      button.dataset.originalLabel = labelNode.textContent;
      labelNode.textContent = label;
    } else if (button.dataset.originalLabel) {
      labelNode.textContent = button.dataset.originalLabel;
    }
  }

  function selectedModelId() {
    return el.modelSelect.value || "gpt-4o-mini";
  }

  function showError(message) {
    el.errorBanner.hidden = false;
    el.errorBanner.textContent = message;
    el.errorBanner.scrollIntoView({ behavior: "smooth", block: "nearest" });
  }

  function clearError() {
    el.errorBanner.hidden = true;
    el.errorBanner.textContent = "";
  }

  // ------------------------------------------------------------ prompt editor

  function updateCounters() {
    const text = el.prompt.value;
    const words = text.trim() ? text.trim().split(/\s+/).length : 0;
    const lines = text ? text.split(/\r?\n/).length : 0;
    el.counters.textContent = `${text.length} characters · ${words} words · ${lines} lines`;
  }

  let countTimer = null;
  function scheduleTokenCount() {
    clearTimeout(countTimer);
    countTimer = setTimeout(refreshTokenCount, 350);
  }

  async function refreshTokenCount() {
    const prompt = el.prompt.value;
    if (!prompt.trim()) {
      el.tokenCounter.textContent = "0 tokens";
      return;
    }
    try {
      const data = await api("/api/count", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ prompt, model_id: selectedModelId() }),
      });
      const counted = data.counted;
      el.tokenCounter.textContent = counted.success
        ? `${counted.token_count} tokens · local tokenizer`
        : "tokens unavailable";
    } catch (err) {
      el.tokenCounter.textContent = "tokens unavailable";
    }
  }

  function renderModels(models) {
    clear(el.modelSelect);
    const groups = new Map();
    for (const model of models) {
      const provider = model.provider || "other";
      if (!groups.has(provider)) {
        const group = document.createElement("optgroup");
        group.label = provider.charAt(0).toUpperCase() + provider.slice(1);
        groups.set(provider, group);
        el.modelSelect.appendChild(group);
      }
      const option = document.createElement("option");
      option.value = model.model_id;
      option.textContent = `${model.display_name} · ${model.model_id}`;
      groups.get(provider).appendChild(option);
    }
    if (models.some((m) => m.model_id === "gpt-4o-mini")) {
      el.modelSelect.value = "gpt-4o-mini";
    }
  }

  function renderExamples(examples) {
    for (const example of examples) {
      const option = document.createElement("option");
      option.value = example.name;
      option.textContent = example.name;
      el.exampleSelect.appendChild(option);
    }
  }

  function renderModes(modes) {
    clear(el.modeSelect);
    const list = modes && modes.length ? modes : [
      { id: "light", label: "Light optimization" },
      { id: "balanced", label: "Balanced optimization" },
      { id: "aggressive", label: "Aggressive optimization" },
      { id: "quality_first", label: "Quality-first optimization" },
    ];
    state.modes = list;
    for (const mode of list) {
      const option = document.createElement("option");
      option.value = mode.id;
      option.textContent = mode.label;
      el.modeSelect.appendChild(option);
    }
    el.modeSelect.value = "balanced";
  }

  // ------------------------------------------------------------ tabs

  function setTab(name) {
    state.activeTab = name;
    for (const btn of document.querySelectorAll(".tab-btn")) {
      const active = btn.dataset.tab === name;
      btn.classList.toggle("active", active);
      btn.setAttribute("aria-selected", active ? "true" : "false");
    }
    for (const panel of document.querySelectorAll(".tab-panel")) {
      panel.hidden = panel.id !== `tab-${name}`;
    }
  }

  // ------------------------------------------------------------ analysis

  function renderAnalysis(data) {
    clearError();
    el.analysisEmpty.hidden = true;
    el.analysisContent.hidden = false;

    const tokens = data.counted.success ? data.counted.token_count : null;
    el.mInputTokens.textContent = numOrDash(tokens);
    el.mInputTokensSub.textContent = data.model.display_name;
    el.mChars.textContent = String(data.prompt_chars ?? el.prompt.value.length);

    if (data.estimate) {
      const estimate = data.estimate;
      el.mInputCost.textContent = `${formatMoney(estimate.input_cost)} ${estimate.currency}`;
      el.mInputCostSub.textContent = `at ${formatMoney(estimate.input_price_per_million)} / 1M input`;
      el.mRequestCost.textContent = `${formatMoney(estimate.per_request_cost)} ${estimate.currency}`;
      el.mRequestCostSub.textContent = estimate.daily_cost !== null && estimate.daily_cost !== undefined
        ? `per request · ${formatMoney(estimate.daily_cost)} / day`
        : "per request · estimate only";
      el.costDetailsWrap.hidden = false;
      el.costExplanation.textContent = data.explanation || "";
    } else {
      el.mInputCost.textContent = "—";
      el.mInputCostSub.textContent = data.cost_error ? "cost not calculated" : "no price for this model";
      el.mRequestCost.textContent = "—";
      el.mRequestCostSub.textContent = data.cost_error ? "cost not calculated" : "no price for this model";
      el.costDetailsWrap.hidden = true;
    }

    el.mTokenizerMethod.textContent = data.counted.success ? data.counted.measurement_method : "unavailable";
    el.mTokenizerNote.textContent = data.counted.assurance_label + (data.counted.error_message ? ` ${data.counted.error_message}` : "");

    renderQuality(data.quality);
    renderClarity(data.review.clarity);
    renderRedundancy(data.review.redundancy);
    renderContradictions(data.review.contradictions);
    renderAmbiguity(data.review.ambiguity);
    renderContext(data.review.context);
    renderStructure(data.review.structure);
    renderSecurity(data.review.security);
    renderFindings(data.analysis);

    setTab("analysis");
  }

  function renderQuality(quality) {
    el.scoreOverall.textContent = quality.overall.toFixed(1);
    let band = "Weak";
    let bandClass = "badge badge-bad";
    if (quality.overall >= 85) { band = "Strong"; bandClass = "badge badge-ok"; }
    else if (quality.overall >= 70) { band = "Good"; bandClass = "badge badge-info"; }
    else if (quality.overall >= 50) { band = "Needs work"; bandClass = "badge badge-warn"; }
    el.scoreBand.textContent = band;
    el.scoreBand.className = bandClass;

    clear(el.scoreDims);
    for (const dim of quality.dimensions) {
      const row = h("div", "dim");
      const top = h("div", "dim-top");
      top.appendChild(h("span", "dim-label", dim.label));
      top.appendChild(h("span", "dim-weight", `weight ${dim.weight}`));
      top.appendChild(h("span", "dim-score", dim.score.toFixed(1)));
      row.appendChild(top);
      const bar = h("div", "bar");
      const fill = h("div", "bar-fill" + (dim.score < 45 ? " bad" : dim.score < 70 ? " warn" : ""));
      fill.style.width = `${Math.max(0, Math.min(100, dim.score))}%`;
      bar.appendChild(fill);
      row.appendChild(bar);
      row.appendChild(h("div", "dim-reason", (dim.reasons || []).join(" · ")));
      el.scoreDims.appendChild(row);
    }

    clear(el.weaknesses);
    if (!quality.weaknesses || quality.weaknesses.length === 0) {
      el.weaknesses.appendChild(h("li", "list-empty", "No dimension scored below 70 on the rubric."));
    } else {
      for (const item of quality.weaknesses) el.weaknesses.appendChild(h("li", null, item));
    }

    clear(el.recommendations);
    if (!quality.recommendations || quality.recommendations.length === 0) {
      el.recommendations.appendChild(h("li", "list-empty", "No recommendation from the rule list."));
    } else {
      for (const item of quality.recommendations) el.recommendations.appendChild(h("li", null, item));
    }
  }

  function renderClarity(clarity) {
    clear(el.clarityChecks);
    const passed = clarity.checks.filter((c) => c.status === "pass").length;
    el.claritySummary.textContent = `${passed} of ${clarity.checks.length} checks pass`;
    const labels = { pass: "pass", warn: "warning", missing: "missing", info: "info" };
    for (const check of clarity.checks) {
      const row = h("div", `check-row ${check.status}`);
      row.appendChild(h("span", "check-dot"));
      const body = h("div", "check-body");
      const label = h("div", "check-label");
      label.appendChild(h("span", null, check.label));
      const badge = h("span", `badge ${check.status === "pass" ? "badge-ok" : check.status === "warn" ? "badge-warn" : check.status === "missing" ? "badge-bad" : "badge-info"}`, labels[check.status] || check.status);
      label.appendChild(badge);
      body.appendChild(label);
      body.appendChild(h("div", "check-detail", check.detail));
      row.appendChild(body);
      el.clarityChecks.appendChild(row);
    }
    clear(el.clarityIssues);
    for (const issue of clarity.issues || []) el.clarityIssues.appendChild(h("div", "note note-warn", issue));
  }

  function renderRedundancy(redundancy) {
    clear(el.redundancyList);
    el.redundancyCount.textContent =
      `${redundancy.items.length} item(s) · ${redundancy.filler_phrases} filler phrase(s) · ` +
      `${redundancy.duplicate_sentences} repeated sentence group(s) · ${redundancy.duplicate_lines} repeated line group(s)`;
    if (!redundancy.items.length) {
      el.redundancyList.appendChild(emptyMessage("No filler phrase or repeated line from the rule list was found."));
      return;
    }
    const kindLabels = { filler_phrase: "filler phrase", duplicate_line: "duplicate line", duplicate_sentence: "duplicate sentence" };
    for (const item of redundancy.items) {
      const card = h("div", "item");
      const head = h("div", "item-head");
      head.appendChild(h("span", "badge badge-suggest", kindLabels[item.kind] || item.kind));
      head.appendChild(h("span", "hint", item.reason));
      card.appendChild(head);
      const pair = h("div", "pair");
      pair.appendChild(h("code", "orig", item.original));
      pair.appendChild(h("span", "arrow", "→"));
      pair.appendChild(h("code", "repl", item.replacement));
      card.appendChild(pair);
      el.redundancyList.appendChild(card);
    }
  }

  function renderContradictions(items) {
    clear(el.contradictionList);
    el.contradictionCount.textContent = `${items.length} possible contradiction(s)`;
    if (!items.length) {
      el.contradictionList.appendChild(emptyMessage("No contradiction pair from the rule list was found."));
      return;
    }
    for (const item of items) {
      const card = h("div", "item");
      const head = h("div", "item-head");
      head.appendChild(h("span", "badge badge-warn", "possible conflict"));
      card.appendChild(head);
      card.appendChild(h("div", "item-text", "Instruction 1:"));
      card.appendChild(h("div", "quote", item.instruction_1));
      card.appendChild(h("div", "item-text", "Instruction 2:"));
      card.appendChild(h("div", "quote", item.instruction_2));
      card.appendChild(h("div", "item-text", `Why: ${item.explanation}`));
      card.appendChild(h("div", "note", `Suggested resolution: ${item.resolution}`));
      el.contradictionList.appendChild(card);
    }
  }

  function renderAmbiguity(items) {
    clear(el.ambiguityList);
    el.ambiguityCount.textContent = `${items.length} vague phrase(s)`;
    if (!items.length) {
      el.ambiguityList.appendChild(emptyMessage("No vague phrase from the rule list was found."));
      return;
    }
    for (const item of items) {
      const card = h("div", "item");
      const head = h("div", "item-head");
      head.appendChild(h("span", "badge badge-warn", item.phrase));
      card.appendChild(head);
      card.appendChild(h("div", "item-text", item.issue));
      card.appendChild(h("div", "note", `Measurable alternative: ${item.suggestion}`));
      el.ambiguityList.appendChild(card);
    }
  }

  function renderContext(items) {
    clear(el.contextList);
    el.contextCount.textContent = `${items.length} item(s)`;
    if (!items.length) {
      el.contextList.appendChild(emptyMessage("No repeated context, background-text, or large-data hint from the rule list was found."));
      return;
    }
    const kindLabels = {
      repeated_context: "repeated context",
      background_text: "background text",
      large_pasted_data: "large pasted data",
      long_prompt: "long prompt",
    };
    for (const item of items) {
      const card = h("div", "item");
      const head = h("div", "item-head");
      head.appendChild(h("span", "badge badge-info", kindLabels[item.kind] || item.kind));
      card.appendChild(head);
      card.appendChild(h("div", "item-text", item.detail));
      card.appendChild(h("div", "note", `Recommendation: ${item.recommendation}`));
      el.contextList.appendChild(card);
    }
  }

  function renderStructure(structure) {
    clear(el.structureBox);
    const chips = h("div", "chips");
    for (const label of structure.present) chips.appendChild(h("span", "chip chip-present", label));
    for (const label of structure.missing) chips.appendChild(h("span", "chip chip-missing", `Missing: ${label}`));
    if (chips.childNodes.length) el.structureBox.appendChild(chips);
    el.structureBox.appendChild(h("div", "item-text", structure.note || ""));
  }

  function renderSecurity(items) {
    clear(el.securityList);
    el.securityCount.textContent = `${items.length} note(s)`;
    if (!items.length) {
      el.securityList.appendChild(emptyMessage("No injection pattern or untrusted-input note was found."));
      return;
    }
    for (const item of items) {
      const card = h("div", "item");
      const head = h("div", "item-head");
      const isThreat = item.kind !== "untrusted_input_guidance";
      head.appendChild(h("span", `badge ${isThreat ? "badge-bad" : "badge-info"}`, item.kind.replace(/_/g, " ")));
      card.appendChild(head);
      if (item.matched) card.appendChild(h("div", "quote", item.matched));
      card.appendChild(h("div", "item-text", item.explanation));
      card.appendChild(h("div", "note", `Recommendation: ${item.recommendation}`));
      el.securityList.appendChild(card);
    }
  }

  function renderFindings(analysis) {
    el.findingsSummary.textContent =
      `${analysis.measurable_count} measured · ${analysis.subjective_count} suggestion(s). ${analysis.summary || ""}`;
    clear(el.findingsList);
    if (!analysis.findings || analysis.findings.length === 0) {
      el.findingsList.appendChild(emptyMessage("No findings from the existing analyzer."));
      return;
    }
    for (const finding of analysis.findings) {
      const card = h("div", "finding");
      const head = h("div", "finding-head");
      head.appendChild(h("span", "finding-type", finding.issue_type));
      head.appendChild(h("span", "badge " + (finding.finding_kind === "measurable_redundancy" ? "badge-measured" : "badge-suggest"),
        finding.finding_kind === "measurable_redundancy" ? "Measured" : "Suggestion"));
      head.appendChild(h("span", `badge sev-${finding.severity}`, finding.severity));
      card.appendChild(head);
      card.appendChild(h("div", "finding-text", finding.explanation));
      card.appendChild(h("div", "finding-action",
        `Location: ${finding.location || "not pinned to a span"} · Safe to automate: ${finding.safe_to_automate ? "yes" : "no"} · Action: ${finding.suggested_action}`));
      el.findingsList.appendChild(card);
    }
  }

  // ------------------------------------------------------------ optimization

  function renderOptimization(data) {
    state.optimize = data;
    state.optimizedText = data.optimized_prompt || "";
    state.optimizedSourcePrompt = data.original_prompt || "";

    el.optimizationEmpty.hidden = true;
    el.optimizationContent.hidden = false;
    el.optimizeTitle.textContent = `${data.mode_label} · before and after`;
    const unchanged = (data.optimized_prompt || "") === (data.original_prompt || "");
    el.optimizeStatus.textContent = unchanged
      ? "No change found"
      : data.used_llm ? "LLM rewrite" : "Rule-based rewrite";

    el.optimizeMessage.textContent = data.message || "";
    el.optimizeMessage.className = "banner " + (data.requirements_validated ? "banner-info" : "banner-warn");

    if (!data.requirements_validated) {
      el.optimizeWarn.hidden = false;
      el.optimizeWarn.textContent =
        "Review needed. These items are not in the rewrite: " + (data.missing_requirements || []).slice(0, 10).join(", ");
    } else {
      el.optimizeWarn.hidden = true;
      el.optimizeWarn.textContent = "";
    }

    el.oBefore.textContent = numOrDash(data.tokens_before);
    el.oAfter.textContent = numOrDash(data.tokens_after);
    el.oSaved.textContent = numOrDash(data.tokens_saved);
    el.oReduction.textContent = data.reduction_pct === null || data.reduction_pct === undefined ? "—" : `${data.reduction_pct}%`;
    el.oCharsBefore.textContent = String(data.chars_before);
    el.oCharsAfter.textContent = String(data.chars_after);
    el.oRedundant.textContent = String(data.redundant_sentences_removed);
    el.oIssues.textContent = `${data.contradictions_detected} / ${data.ambiguities_detected}`;
    el.oQualityBefore.textContent = data.quality_before.overall.toFixed(1);
    el.oQualityAfter.textContent = data.quality_after.overall.toFixed(1);
    const delta = data.quality_after.overall - data.quality_before.overall;
    el.oQualityDelta.textContent = delta === 0
      ? "no change"
      : `${delta > 0 ? "+" : ""}${delta.toFixed(1)} points`;

    el.originalText.value = data.original_prompt || "";
    el.optimizedText.value = data.optimized_prompt || "";

    clear(el.optimizeNotes);
    if (!data.notes || data.notes.length === 0) {
      el.optimizeNotes.appendChild(emptyMessage("No notes."));
    } else {
      for (const note of data.notes) el.optimizeNotes.appendChild(h("div", "note", note));
    }
    el.optimizeFootnote.textContent =
      `${data.mode_description} Token counts use the selected model's local tokenizer. ` +
      "Savings are estimates, not actual savings. Quality scores come from the fixed rule rubric.";

    el.copyOptimizedBtn.disabled = !state.optimizedText;
    el.downloadOptimizedBtn.disabled = !state.optimizedText;
    el.useOptimizedBtn.disabled = !state.optimizedText;

    setTab("optimization");
  }

  // ------------------------------------------------------------ testing

  function updateDryRunAvailability() {
    el.dryRunBtn.disabled = !state.llmAvailable;
    if (!state.llmAvailable) {
      el.dryRunHint.textContent =
        "A dry run calls the LLM. Add GEMINI_API_KEY or OPENAI_API_KEY to .env, then restart the server.";
    } else {
      el.dryRunHint.textContent =
        `Runs on ${state.llmProvider} · ${state.llmModel} with temperature 0.0. ` +
        "The test input is appended under \"--- INPUT DATA ---\" for both prompts. " +
        "Each prompt gets up to 400 output tokens per call.";
    }
  }

  function selectCase(id) {
    const testCase = state.cases.find((item) => item.id === id) || null;
    state.selectedCase = testCase;
    if (!testCase) {
      el.caseDetails.hidden = true;
      return;
    }
    el.caseDetails.hidden = false;
    el.caseCategory.textContent = testCase.category.replace(/_/g, " ");
    el.caseId.textContent = testCase.id;
    el.caseBehavior.textContent = testCase.expected_behavior;
    el.caseCriteria.textContent = testCase.evaluation_criteria;
    el.caseExpected.textContent = testCase.expected_output
      ? testCase.expected_output
      : "Not determinable for this case.";
    el.testInput.value = testCase.input;
  }

  async function generateSynthetic() {
    let count = Number(el.syntheticCount.value);
    if (!Number.isInteger(count) || count < 1) count = 12;
    count = Math.min(60, count);
    const seed = Number.isFinite(Number(el.syntheticSeed.value)) ? Math.trunc(Number(el.syntheticSeed.value)) : 42;
    el.syntheticCount.value = count;
    el.syntheticSeed.value = seed;
    setLoading(el.generateSyntheticBtn, true, "Generating…");
    try {
      const data = await api("/api/synthetic", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ count, seed }),
      });
      state.cases = data.cases || [];
      clear(el.caseSelect);
      for (const testCase of state.cases) {
        const option = document.createElement("option");
        option.value = testCase.id;
        option.textContent = `${testCase.id} · ${testCase.category.replace(/_/g, " ")}`;
        el.caseSelect.appendChild(option);
      }
      el.syntheticMeta.textContent =
        `Generated ${data.count} synthetic test case(s) with seed ${seed}. ` +
        "All rows are labeled synthetic and contain no real user data.";
      if (state.cases.length) {
        el.caseSelect.value = state.cases[0].id;
        selectCase(state.cases[0].id);
      } else {
        state.selectedCase = null;
        el.caseDetails.hidden = true;
        el.testInput.value = "";
      }
    } catch (err) {
      showError(err.message || String(err));
    } finally {
      setLoading(el.generateSyntheticBtn, false);
    }
  }

  function responseText(side) {
    const runs = side.runs || [];
    if (!runs.length) return "No run recorded.";
    return runs.map((run, index) => {
      const prefix = runs.length > 1 ? `--- Run ${index + 1} ---\n` : "";
      if (run.error) return `${prefix}[Request failed] ${run.error}`;
      return prefix + (run.response || "");
    }).join("\n\n");
  }

  function sideMeta(side) {
    const run = (side.runs || [])[0];
    if (!run) return "";
    const parts = [];
    if (run.prompt_tokens !== null && run.prompt_tokens !== undefined) parts.push(`Input tokens (provider): ${run.prompt_tokens}`);
    else parts.push("Input tokens: provider usage unavailable");
    if (run.completion_tokens !== null && run.completion_tokens !== undefined) parts.push(`Output tokens (provider): ${run.completion_tokens}`);
    if (run.latency_ms !== null && run.latency_ms !== undefined) parts.push(`Latency: ${run.latency_ms} ms`);
    if (run.estimated_cost !== null && run.estimated_cost !== undefined) parts.push(`Estimated cost: ${formatMoney(run.estimated_cost)}`);
    else if (run.cost_note) parts.push(`Cost: ${run.cost_note}`);
    return parts.join(" · ");
  }

  function renderCheckTable(report) {
    clear(el.checkTable);
    const labels = {
      instruction_following: "Instruction following",
      completeness: "Completeness",
      hallucination_resistance: "Hallucination resistance",
      formatting_consistency: "Formatting consistency",
    };
    const table = h("table", "data-table");
    const thead = document.createElement("thead");
    const headRow = document.createElement("tr");
    for (const label of ["Check", "Original", "Optimized", "Difference"]) headRow.appendChild(h("th", null, label));
    thead.appendChild(headRow);
    table.appendChild(thead);
    const tbody = document.createElement("tbody");
    for (const key of Object.keys(labels)) {
      const original = report.original.mean_checks[key];
      const optimized = report.optimized.mean_checks[key];
      const row = document.createElement("tr");
      row.appendChild(h("td", null, labels[key]));
      row.appendChild(h("td", null, original === null || original === undefined ? "n/a" : original.toFixed(1)));
      row.appendChild(h("td", null, optimized === null || optimized === undefined ? "n/a" : optimized.toFixed(1)));
      let deltaText = "n/a";
      let deltaClass = "delta-same";
      if (original !== null && original !== undefined && optimized !== null && optimized !== undefined) {
        const diff = optimized - original;
        if (diff > 0) { deltaText = `+${diff.toFixed(1)}`; deltaClass = "delta-good"; }
        else if (diff < 0) { deltaText = diff.toFixed(1); deltaClass = "delta-bad"; }
        else { deltaText = "0.0"; }
      }
      row.appendChild(h("td", deltaClass, deltaText));
      tbody.appendChild(row);
    }
    table.appendChild(tbody);
    el.checkTable.appendChild(table);
  }

  function renderDryRun(report) {
    el.dryRunResults.hidden = false;
    state.dryRun = report;
    el.dryRunMeta.textContent =
      `${report.execution_provider} · ${report.execution_model} · ${report.runs_per_prompt} run(s) per prompt · ` +
      `temperature ${report.temperature} · max ${report.max_output_tokens} output tokens per call`;

    const bad =
      report.final_recommendation.startsWith("Dry run incomplete") ||
      report.final_recommendation.includes("fewer measurable checks");
    el.dryRunRecommendation.textContent = report.final_recommendation;
    el.dryRunRecommendation.className = "banner " + (bad ? "banner-warn" : "banner-info");

    el.dOrigIn.textContent = numOrDash(report.provider_prompt_tokens_original);
    el.dOptIn.textContent = numOrDash(report.provider_prompt_tokens_optimized);
    el.dSemantic.textContent = report.semantic_preservation === null || report.semantic_preservation === undefined
      ? "—"
      : `${report.semantic_preservation}%`;

    el.respOriginal.textContent = responseText(report.original);
    el.respOriginalMeta.textContent = sideMeta(report.original);
    el.respOptimized.textContent = responseText(report.optimized);
    el.respOptimizedMeta.textContent = sideMeta(report.optimized);

    renderCheckTable(report);

    clear(el.checkNotes);
    el.checkNotes.appendChild(h("div", "note", report.harness_note || ""));
    for (const [label, side] of [["Original", report.original], ["Optimized", report.optimized]]) {
      const first = (side.runs || [])[0];
      if (!first) continue;
      for (const note of first.check_notes || []) el.checkNotes.appendChild(h("div", "note", `${label}: ${note}`));
    }

    clear(el.dryRunCaveats);
    for (const caveat of report.caveats || []) el.dryRunCaveats.appendChild(h("div", "note", caveat));
  }

  async function runDryRun() {
    const original = state.optimizedSourcePrompt || el.prompt.value || "";
    if (!state.optimizedText) {
      toast("Optimize a prompt first.");
      setTab("optimization");
      return;
    }
    if (!original.trim()) {
      toast("Paste and optimize a prompt first.");
      return;
    }
    if (!state.llmAvailable) {
      toast("Add GEMINI_API_KEY or OPENAI_API_KEY to .env and restart the server.");
      return;
    }
    clearError();
    setLoading(el.dryRunBtn, true, "Running…");
    try {
      const data = await api("/api/dryrun", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          original_prompt: original,
          optimized_prompt: state.optimizedText,
          test_input: el.testInput.value || "",
          model_id: selectedModelId(),
          runs: Number(el.runsSelect.value) || 1,
          expected_output: state.selectedCase ? state.selectedCase.expected_output : null,
          evaluation_criteria: state.selectedCase ? state.selectedCase.evaluation_criteria : null,
        }),
      });
      renderDryRun(data);
      await refreshMetrics();
    } catch (err) {
      showError(err.message || String(err));
    } finally {
      setLoading(el.dryRunBtn, false);
    }
  }

  // ------------------------------------------------------------ metrics

  function renderMetrics(data) {
    const summary = data.summary || {};
    const cards = [
      ["Requests", summary.requests],
      ["Optimizations", summary.optimizations],
      ["Dry runs", summary.dry_runs],
      ["Mean reduction", summary.mean_reduction_pct === null || summary.mean_reduction_pct === undefined ? "—" : `${summary.mean_reduction_pct}%`],
      ["Mean latency", summary.mean_latency_ms === null || summary.mean_latency_ms === undefined ? "—" : `${summary.mean_latency_ms} ms`],
      ["Provider tokens", summary.total_provider_tokens],
      ["Estimated tokens saved", summary.total_tokens_saved_estimate],
      ["Estimated cost total", summary.total_estimated_cost === null || summary.total_estimated_cost === undefined ? "—" : formatMoney(summary.total_estimated_cost)],
    ];
    clear(el.metricsSummary);
    for (const [label, value] of cards) {
      const card = h("div", "metric metric-inline");
      card.appendChild(h("span", "metric-label", label));
      card.appendChild(h("span", "metric-value metric-value-sm", value === null || value === undefined ? "—" : value));
      el.metricsSummary.appendChild(card);
    }
    el.metricsNote.textContent = data.note || "";
    clear(el.metricsTable);
    if (!data.metrics || data.metrics.length === 0) {
      el.metricsTable.appendChild(emptyMessage("No runs recorded yet. Metrics appear after you optimize or run a dry run."));
      return;
    }
    const table = h("table", "data-table");
    const thead = document.createElement("thead");
    const headRow = document.createElement("tr");
    for (const label of ["Time (UTC)", "Kind", "Mode / runs", "Tokens (before → after)", "Reduction", "Quality before → after", "Latency", "Cost / source"]) {
      headRow.appendChild(h("th", null, label));
    }
    thead.appendChild(headRow);
    table.appendChild(thead);
    const tbody = document.createElement("tbody");
    for (const item of (data.metrics || []).slice(0, 30)) {
      const row = document.createElement("tr");
      const isDry = item.kind === "dryrun";
      const before = isDry ? item.provider_prompt_tokens_before : item.tokens_before;
      const after = isDry ? item.provider_prompt_tokens_after : item.tokens_after;
      const sourceLabel = item.token_source === "local_tokenizer" ? " (local)" : item.token_source === "provider_reported" ? " (provider)" : "";
      const cells = [
        (item.timestamp || "").replace("T", " "),
        isDry ? "dry run" : "optimize",
        isDry ? `${item.provider || ""} ${item.execution_model || ""} · ${item.runs || 1} run(s)`.trim()
              : `${item.mode || ""} · ${item.used_llm ? "LLM" : "rules"}`,
        `${numOrDash(before)} → ${numOrDash(after)}${sourceLabel}`,
        item.reduction_pct === null || item.reduction_pct === undefined ? "—" : `${item.reduction_pct}%`,
        `${numOrDash(item.quality_before)} → ${numOrDash(item.quality_after)}`,
        item.latency_ms === null || item.latency_ms === undefined ? "—" : `${item.latency_ms} ms`,
        `${item.estimated_cost === null || item.estimated_cost === undefined ? "—" : formatMoney(item.estimated_cost)}` +
          (item.provider_tokens ? ` · ${item.provider_tokens} provider tokens` : ""),
      ];
      for (const cell of cells) row.appendChild(h("td", null, cell));
      tbody.appendChild(row);
    }
    table.appendChild(tbody);
    el.metricsTable.appendChild(table);
  }

  async function refreshMetrics() {
    try {
      const data = await api("/api/metrics");
      renderMetrics(data);
    } catch (err) {
      el.metricsTable.textContent = "";
      el.metricsTable.appendChild(emptyMessage("Could not load metrics: " + (err.message || String(err))));
    }
  }

  // ------------------------------------------------------------ actions

  async function copyText(text, label) {
    if (!text) return;
    try {
      await navigator.clipboard.writeText(text);
      toast(`${label} copied.`);
    } catch (err) {
      const temp = document.createElement("textarea");
      temp.value = text;
      document.body.appendChild(temp);
      temp.select();
      try { document.execCommand("copy"); } catch (e) { /* ignore */ }
      temp.remove();
      toast(`${label} copied.`);
    }
  }

  function downloadText(text, filename, type) {
    if (!text) return;
    const blob = new Blob([text], { type });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = filename;
    document.body.appendChild(link);
    link.click();
    link.remove();
    URL.revokeObjectURL(url);
  }

  async function runAnalyze() {
    const prompt = el.prompt.value;
    if (!prompt.trim()) {
      showError("Paste a prompt first.");
      return;
    }
    clearError();
    setLoading(el.analyzeBtn, true, "Analyzing…");
    try {
      const payload = {
        prompt,
        model_id: selectedModelId(),
        output_tokens: 0,
        cached_input_tokens: Math.max(0, Number(el.cachedTokens.value) || 0),
        cache_write_tokens: Math.max(0, Number(el.cacheWriteTokens.value) || 0),
        requests_per_day: el.requestsPerDay.value === "" ? null : Math.max(0, Number(el.requestsPerDay.value) || 0),
        use_framing: el.useFraming.checked,
      };
      const data = await api("/api/analyze", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      renderAnalysis(data);
    } catch (err) {
      showError(err.message || String(err));
    } finally {
      setLoading(el.analyzeBtn, false);
    }
  }

  async function runOptimize() {
    const prompt = el.prompt.value;
    if (!prompt.trim()) {
      showError("Paste a prompt first.");
      return;
    }
    clearError();
    setLoading(el.optimizeBtn, true, "Optimizing…");
    try {
      const data = await api("/api/optimize", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          prompt,
          model_id: selectedModelId(),
          mode: el.modeSelect.value || "balanced",
          use_llm: state.llmAvailable && el.useLlm.checked,
        }),
      });
      renderOptimization(data);
      await refreshMetrics();
    } catch (err) {
      showError(err.message || String(err));
    } finally {
      setLoading(el.optimizeBtn, false);
    }
  }

  // ------------------------------------------------------------ events

  function bindEvents() {
    for (const btn of document.querySelectorAll(".tab-btn")) {
      btn.addEventListener("click", () => setTab(btn.dataset.tab));
    }

    el.prompt.addEventListener("input", () => {
      updateCounters();
      scheduleTokenCount();
    });

    el.prompt.addEventListener("keydown", (event) => {
      if ((event.ctrlKey || event.metaKey) && event.key === "Enter") {
        event.preventDefault();
        runOptimize();
      }
    });

    el.analyzeBtn.addEventListener("click", runAnalyze);
    el.optimizeBtn.addEventListener("click", runOptimize);

    el.modelSelect.addEventListener("change", () => {
      scheduleTokenCount();
    });

    el.exampleSelect.addEventListener("change", () => {
      const name = el.exampleSelect.value;
      const example = state.examples.find((item) => item.name === name);
      if (example) {
        el.prompt.value = example.text;
        updateCounters();
        scheduleTokenCount();
        el.prompt.focus();
      }
    });

    el.pasteBtn.addEventListener("click", async () => {
      try {
        const text = await navigator.clipboard.readText();
        if (!text) {
          toast("Clipboard is empty.");
          return;
        }
        el.prompt.value = text;
        updateCounters();
        scheduleTokenCount();
        toast("Prompt pasted.");
      } catch (err) {
        toast("Clipboard access was blocked. Click the prompt box and press Ctrl+V.");
      }
    });

    el.clearBtn.addEventListener("click", () => {
      el.prompt.value = "";
      updateCounters();
      scheduleTokenCount();
      clearError();
      el.prompt.focus();
    });

    el.copyOptimizedBtn.addEventListener("click", () => copyText(state.optimizedText, "Optimized prompt"));
    el.downloadOptimizedBtn.addEventListener("click", () =>
      downloadText(state.optimizedText, "optimized-prompt.txt", "text/plain;charset=utf-8"));
    el.useOptimizedBtn.addEventListener("click", () => {
      if (!state.optimizedText) return;
      el.prompt.value = state.optimizedText;
      updateCounters();
      scheduleTokenCount();
      el.prompt.focus();
      toast("Optimized prompt loaded into the editor.");
    });

    el.generateSyntheticBtn.addEventListener("click", generateSynthetic);
    el.caseSelect.addEventListener("change", () => selectCase(el.caseSelect.value));
    el.dryRunBtn.addEventListener("click", runDryRun);
    el.refreshMetricsBtn.addEventListener("click", refreshMetrics);
  }

  // ------------------------------------------------------------ init

  async function init() {
    bindEvents();
    updateCounters();
    try {
      const [modelsData, examplesData, health] = await Promise.all([
        api("/api/models"),
        api("/api/examples"),
        api("/api/health"),
      ]);
      state.models = modelsData.models || [];
      state.examples = examplesData.examples || [];
      state.llmAvailable = Boolean(health.llm_available);
      state.llmProvider = health.llm_provider || null;
      state.llmModel = health.llm_model || null;
      renderModels(state.models);
      renderExamples(state.examples);
      renderModes(health.modes);
      if (state.llmAvailable) {
        el.llmOption.hidden = false;
        el.useLlm.checked = true;
        el.llmLabel.textContent =
          `Also use an LLM rewrite · ${state.llmProvider} (sends the prompt to your API provider)`;
      }
    } catch (err) {
      showError("Could not load the server data: " + (err.message || String(err)));
    }
    updateDryRunAvailability();
    await refreshMetrics();
    scheduleTokenCount();
  }

  init();
})();
