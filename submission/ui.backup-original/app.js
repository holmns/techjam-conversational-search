const ui = {
  runtimeStrip: document.querySelector("#runtime-strip"),
  scenarioControl: document.querySelector("#scenario-control"),
  scenarioSelect: document.querySelector("#scenario-select"),
  newSession: document.querySelector("#new-session"),
  runTurn: document.querySelector("#run-turn"),
  autoPlay: document.querySelector("#auto-play"),
  simulatorComposer: document.querySelector("#simulator-composer"),
  queuedMessage: document.querySelector("#queued-message"),
  humanComposer: document.querySelector("#human-composer"),
  humanMessage: document.querySelector("#human-message"),
  conversationFeed: document.querySelector("#conversation-feed"),
  traceContent: document.querySelector("#trace-content"),
  sessionId: document.querySelector("#session-id"),
  sessionKind: document.querySelector("#session-kind"),
  latency: document.querySelector("#latency-badge"),
  metricTurn: document.querySelector("#metric-turn"),
  metricPool: document.querySelector("#metric-pool"),
  metricOutcome: document.querySelector("#metric-outcome"),
  toast: document.querySelector("#toast"),
  modeButtons: [...document.querySelectorAll(".mode-button")],
};

const store = {
  bootstrap: null,
  session: null,
  mode: "evaluator",
  busy: false,
  autoTimer: null,
};

function escapeHtml(value) {
  return String(value ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#039;");
}

function formatNumber(value) {
  return new Intl.NumberFormat("en-US", { notation: value > 9999 ? "compact" : "standard" }).format(value || 0);
}

function formatPrice(value) {
  if (value === null || value === undefined) return "Price n/a";
  return new Intl.NumberFormat("en-US", { style: "currency", currency: "USD" }).format(value);
}

function titleCase(value) {
  return String(value || "")
    .replaceAll("_", " ")
    .replace(/\b\w/g, (letter) => letter.toUpperCase());
}

function productInitial(product) {
  const source = product.brand || product.title || "P";
  return source.trim().charAt(0).toUpperCase();
}

function paletteFor(value) {
  let hash = 0;
  for (const character of String(value || "")) hash = (hash * 31 + character.charCodeAt(0)) >>> 0;
  return (hash % 5) + 1;
}

async function api(path, options = {}) {
  const response = await fetch(path, {
    method: options.method || "GET",
    headers: options.body ? { "Content-Type": "application/json" } : {},
    body: options.body ? JSON.stringify(options.body) : undefined,
  });
  const payload = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(payload.error || `Request failed with status ${response.status}`);
  return payload;
}

function setBusy(value) {
  store.busy = value;
  const complete = Boolean(store.session?.complete);
  ui.runTurn.disabled = value || complete;
  ui.newSession.disabled = value;
  ui.scenarioSelect.disabled = value;
  ui.modeButtons.forEach((button) => { button.disabled = value; });
  ui.humanComposer.querySelector("button").disabled = value || complete;
  ui.humanMessage.disabled = value || complete;
  document.body.classList.toggle("is-busy", value);
}

function showToast(message) {
  ui.toast.textContent = message;
  ui.toast.classList.add("is-visible");
  window.clearTimeout(showToast.timer);
  showToast.timer = window.setTimeout(() => ui.toast.classList.remove("is-visible"), 3200);
}

function stopAuto() {
  window.clearTimeout(store.autoTimer);
  store.autoTimer = null;
  ui.autoPlay.checked = false;
}

async function start() {
  try {
    store.bootstrap = await api("/api/bootstrap");
    renderBootstrap();
    await createSession();
  } catch (error) {
    showFatal(error.message);
  }
}

function renderBootstrap() {
  const data = store.bootstrap;
  ui.scenarioSelect.innerHTML = data.scenarios
    .map((scenario) => `<option value="${escapeHtml(scenario.id)}">${escapeHtml(titleCase(scenario.label))} · ${scenario.count}</option>`)
    .join("");
  if (data.scenarios.some((scenario) => scenario.id === "intent_override")) {
    ui.scenarioSelect.value = "intent_override";
  }
  const remote = data.runtime.llm ? "LLM ready" : "deterministic mode";
  const dense = data.runtime.dense === "cached" ? "dense index cached" : `dense ${data.runtime.dense}`;
  ui.runtimeStrip.innerHTML = `
    <span class="runtime-item"><i class="status-dot"></i>${formatNumber(data.catalog_size)} products</span>
    <span class="runtime-item"><i class="status-dot ${data.runtime.llm ? "" : "is-muted"}"></i>${escapeHtml(remote)}</span>
    <span class="runtime-item">${escapeHtml(dense)}</span>
  `;
}

async function createSession() {
  stopAuto();
  setBusy(true);
  renderLoading();
  try {
    store.session = await api("/api/sessions", {
      method: "POST",
      body: { mode: store.mode, scenario: ui.scenarioSelect.value || "buying" },
    });
    render();
    if (store.mode === "human") window.setTimeout(() => ui.humanMessage.focus(), 0);
  } catch (error) {
    showToast(error.message);
    showFatal(error.message);
  } finally {
    setBusy(false);
  }
}

async function runTurn(message = null) {
  if (store.busy || !store.session || store.session.complete) return;
  setBusy(true);
  try {
    store.session = await api(`/api/sessions/${store.session.session_id}/turn`, {
      method: "POST",
      body: message === null ? {} : { message },
    });
    render();
  } catch (error) {
    showToast(error.message);
    stopAuto();
  } finally {
    setBusy(false);
  }
  if (store.mode === "evaluator" && ui.autoPlay.checked && !store.session.complete) {
    store.autoTimer = window.setTimeout(() => runTurn(), 950);
  } else if (store.session?.complete) {
    stopAuto();
  }
}

function renderLoading() {
  ui.conversationFeed.innerHTML = `<div class="loading-state"><span class="loader"></span><p>Opening a live session...</p></div>`;
  ui.traceContent.innerHTML = `<div class="loading-state compact"><span class="loader"></span><p>Waiting for trace data...</p></div>`;
}

function showFatal(message) {
  ui.conversationFeed.innerHTML = `
    <div class="empty-conversation"><div>
      <span class="empty-glyph">!</span>
      <h3>The demo did not start.</h3>
      <p>${escapeHtml(message)}</p>
    </div></div>`;
}

function render() {
  renderSessionChrome();
  renderConversation();
  renderTrace();
}

function renderSessionChrome() {
  const session = store.session;
  const trace = session.trace || {};
  ui.sessionKind.textContent = store.mode === "evaluator"
    ? `${titleCase(session.scenario?.type)} · ${session.scenario?.difficulty || "sample"}`
    : "Typed conversation";
  ui.sessionId.textContent = store.mode === "evaluator"
    ? session.scenario.sample_id
    : session.session_id.slice(0, 10);
  ui.latency.textContent = `${formatNumber(session.metrics.latency_ms)} ms`;
  ui.metricTurn.textContent = `${session.turn} / ${store.bootstrap.max_turns}`;
  ui.metricPool.textContent = trace.pool === undefined ? "..." : formatNumber(trace.pool);

  ui.metricOutcome.className = "";
  if (session.metrics.hit) {
    ui.metricOutcome.textContent = `Hit · R${session.metrics.best_rank}`;
    ui.metricOutcome.classList.add("is-hit");
  } else if (session.complete && store.mode === "evaluator") {
    ui.metricOutcome.textContent = "Miss";
    ui.metricOutcome.classList.add("is-miss");
  } else if (store.mode === "human") {
    ui.metricOutcome.textContent = session.turn ? "Live" : "Waiting";
  } else {
    ui.metricOutcome.textContent = "Searching";
  }

  ui.scenarioControl.hidden = store.mode !== "evaluator";
  ui.simulatorComposer.hidden = store.mode !== "evaluator";
  ui.humanComposer.hidden = store.mode !== "human";
  ui.queuedMessage.textContent = session.complete
    ? session.metrics.hit
      ? `Target found on turn ${session.metrics.hit_turn} at rank ${session.metrics.best_rank}.`
      : "This evaluator session is complete."
    : session.next_message || "Waiting for the evaluator.";
  ui.runTurn.disabled = store.busy || session.complete;
  ui.humanMessage.disabled = store.busy || session.complete;
  ui.humanComposer.querySelector("button").disabled = store.busy || session.complete;
  ui.runTurn.innerHTML = session.complete
    ? `Session complete`
    : `Run next turn <svg viewBox="0 0 20 20" aria-hidden="true"><path d="m7 4 6 6-6 6"></path></svg>`;
}

function renderConversation() {
  const session = store.session;
  if (!session.messages.length) {
    ui.conversationFeed.innerHTML = `
      <div class="empty-conversation"><div>
        <span class="empty-glyph">A</span>
        <h3>Your turn to shop.</h3>
        <p>Describe what you want, set a budget, rule something out, or change your mind halfway through.</p>
      </div></div>`;
    return;
  }

  ui.conversationFeed.innerHTML = session.messages.map(renderExchange).join("");
  window.requestAnimationFrame(() => {
    ui.conversationFeed.scrollTop = ui.conversationFeed.scrollHeight;
  });
}

function renderExchange(exchange) {
  const recommendations = exchange.agent.recommendations || [];
  return `
    <section class="exchange">
      <div class="turn-rule">Turn ${exchange.turn}</div>
      ${renderMessage(exchange.user, "user")}
      ${renderMessage(exchange.agent, "agent")}
      ${recommendations.length ? `<div class="recommendation-rack">${recommendations.map(renderProduct).join("")}</div>` : ""}
    </section>`;
}

function renderMessage(message, role) {
  const ask = role === "agent" && message.ask_attribute
    ? `<span class="agent-ask">ask_attribute = ${escapeHtml(message.ask_attribute)}</span>`
    : "";
  return `
    <div class="message-row ${role}">
      <span class="avatar">${role === "agent" ? "AG" : store.mode === "evaluator" ? "EV" : "YOU"}</span>
      <div class="message-stack">
        <span class="speaker-label">${escapeHtml(message.label)}</span>
        <div class="bubble">${escapeHtml(message.text)}${ask}</div>
      </div>
    </div>`;
}

function renderProduct(product) {
  const rating = product.rating ? `${product.rating.toFixed(1)} / 5` : "No rating";
  const target = product.is_target ? `<span class="target-chip">Ground truth</span>` : "";
  const score = product.soft_score === null || product.soft_score === undefined
    ? ""
    : `<span>soft ${Number(product.soft_score).toFixed(3)}</span>`;
  return `
    <article class="product-card ${product.is_target ? "is-target" : ""}">
      <div class="product-tile palette-${paletteFor(product.parent_asin)}">${escapeHtml(productInitial(product))}</div>
      <div class="product-copy">
        <div class="product-position"><span>Rank ${product.rank} · ${escapeHtml(product.parent_asin)}</span>${target}</div>
        <h3 class="product-title">${escapeHtml(product.title)}</h3>
        <div class="product-meta">
          <strong>${escapeHtml(formatPrice(product.price))}</strong>
          <span>${escapeHtml(rating)}</span>
          <span>${formatNumber(product.reviews)} reviews</span>
          ${score}
        </div>
      </div>
    </article>`;
}

function renderTrace() {
  const session = store.session;
  const trace = session.trace || {};
  if (!Object.keys(trace).length) {
    ui.traceContent.innerHTML = `
      <div class="empty-conversation"><div>
        <span class="empty-glyph">T</span>
        <h3>No turn yet.</h3>
        <p>The parser, retrieval lanes, and candidate funnel will appear after your first message.</p>
      </div></div>`;
    return;
  }

  const route = titleCase(trace.route || session.state.route);
  const confidence = Math.round(Number(trace.route_confidence || 0) * 100);
  const ask = trace.ask === null || trace.ask === undefined ? "none" : trace.ask;
  const emission = trace.expanded ? "expanded" : "single guess";
  ui.traceContent.innerHTML = `
    <div class="trace-summary-grid">
      ${traceStat("Route", `${route} · ${confidence}%`)}
      ${traceStat("Parser", titleCase(trace.parsed?.kind || "unknown"))}
      ${traceStat("Clarifier", ask)}
      ${traceStat("Emission gate", emission)}
    </div>
    ${renderPipeline(trace)}
    ${renderFunnel(trace)}
    ${renderEvidence(trace)}
    ${renderLanes(trace)}
    ${renderQuery(trace)}
    ${session.target ? renderGroundTruth(session) : renderProfile(session)}
  `;
}

function traceStat(label, value) {
  return `<div class="trace-stat"><span>${escapeHtml(label)}</span><strong title="${escapeHtml(value)}">${escapeHtml(value)}</strong></div>`;
}

function renderPipeline(trace) {
  const steps = [
    ["Parse", `${trace.parsed?.phrases?.length || 0} phrase${trace.parsed?.phrases?.length === 1 ? "" : "s"}`],
    ["Update state", `${trace.slots?.length || 0} slots`],
    ["Route", `${trace.route} / ${Math.round((trace.route_confidence || 0) * 100)}%`],
    ["Retrieve", `${formatNumber(trace.pool)} candidates`],
    ["Clarify", trace.ask || "no question"],
    ["Emit", `${trace.emitted} result${trace.emitted === 1 ? "" : "s"}`],
  ];
  return `
    <section class="trace-section">
      <header class="trace-section-header"><h3>Decision path</h3><span>live code path</span></header>
      <div class="pipeline">
        ${steps.map((step, index) => `
          <div class="pipeline-step">
            <span class="pipeline-index">${index + 1}</span>
            <span class="pipeline-name">${escapeHtml(step[0])}</span>
            <span class="pipeline-value" title="${escapeHtml(step[1])}">${escapeHtml(step[1])}</span>
          </div>`).join("")}
      </div>
    </section>`;
}

function renderFunnel(trace) {
  return `
    <section class="trace-section">
      <header class="trace-section-header"><h3>Candidate funnel</h3><span>hard evidence first</span></header>
      <div class="funnel">
        <div class="funnel-node"><strong>${formatNumber(trace.pool)}</strong><span>pool</span></div>
        <span class="funnel-arrow">›</span>
        <div class="funnel-node"><strong>${formatNumber(trace.ambiguity)}</strong><span>top tier</span></div>
        <span class="funnel-arrow">›</span>
        <div class="funnel-node"><strong>${formatNumber(trace.emitted)}</strong><span>emitted</span></div>
      </div>
    </section>`;
}

function renderEvidence(trace) {
  const slots = trace.slots || [];
  const body = slots.length
    ? `<div class="chip-list">${slots.map((slot) => `
        <span class="evidence-chip ${slot.indexed ? "is-indexed" : ""}" title="${escapeHtml(`${slot.attribute}, weight ${slot.weight}`)}">
          <i></i><span>${escapeHtml(slot.text)}</span>
        </span>`).join("")}</div>`
    : `<div class="empty-inline">No constraints have landed in the slot ledger yet.</div>`;
  return `
    <section class="trace-section">
      <header class="trace-section-header"><h3>Evidence ledger</h3><code>${trace.evidence || 0} exact</code></header>
      ${body}
    </section>`;
}

function renderLanes(trace) {
  const laneLabels = [
    ["exact", "hard tier"],
    ["lexical", `w ${trace.weights?.lexical ?? 0}`],
    ["dense", `w ${trace.weights?.dense ?? 0}`],
    ["prior", `w ${trace.weights?.prior ?? 0}`],
    ["llm_interpret", "gated"],
    ["llm_rerank", "gated"],
  ];
  const maxWeight = Math.max(...Object.values(trace.weights || {}).map(Number), 1);
  return `
    <section class="trace-section">
      <header class="trace-section-header"><h3>Retrieval lanes</h3><span>${escapeHtml(trace.route)} weights</span></header>
      <div class="lane-list">
        ${laneLabels.map(([name, label]) => {
          const active = Boolean(trace.lanes?.[name]);
          const weight = Number(trace.weights?.[name] || (name === "exact" ? trace.weights?.exact : 0));
          const width = name.startsWith("llm") ? 100 : Math.max(8, (weight / maxWeight) * 100);
          const widthClass = Math.min(100, Math.max(10, Math.ceil(width / 10) * 10));
          return `
            <div class="lane ${active ? "is-on" : ""}">
              <span class="lane-name"><i class="lane-dot"></i>${escapeHtml(name.replace("llm_", "LLM ").replace("_", " "))}</span>
              <span class="lane-track"><i class="lane-bar lane-width-${widthClass}"></i></span>
              <span class="lane-value">${active ? escapeHtml(label) : "off"}</span>
            </div>`;
        }).join("")}
      </div>
    </section>`;
}

function renderQuery(trace) {
  return `
    <section class="trace-section">
      <header class="trace-section-header"><h3>Query memory</h3><span>${trace.query?.length || 0} chars</span></header>
      <div class="query-box">${escapeHtml(trace.query || "No query text yet.")}</div>
    </section>`;
}

function renderGroundTruth(session) {
  const target = session.target;
  const card = session.scenario.intent_card;
  const constraints = [...(card.hard_constraints || []), ...(card.soft_preferences || [])];
  const disclosed = new Set(session.scenario.disclosed || []);
  return `
    <section class="trace-section">
      <header class="trace-section-header"><h3>Evaluator ground truth</h3><code>${escapeHtml(session.scenario.sample_id)}</code></header>
      <div class="target-card">
        <span class="target-status ${session.metrics.hit ? "is-hit" : ""}">${session.metrics.hit ? `Found · rank ${session.metrics.best_rank}` : "Hidden target"}</span>
        <h4>${escapeHtml(target.title)}</h4>
        <code>${escapeHtml(target.parent_asin)}</code>
        <div class="target-meta">
          <span>${escapeHtml(target.category)}</span>
          <span>${escapeHtml(formatPrice(target.price))}</span>
          <span>${target.rating.toFixed(1)} / 5</span>
        </div>
      </div>
      <div class="intent-list">
        ${constraints.map((constraint) => `
          <div class="intent-item ${disclosed.has(constraint) ? "is-disclosed" : ""}">
            <i></i><span>${escapeHtml(constraint)}</span>
          </div>`).join("")}
      </div>
    </section>`;
}

function renderProfile(session) {
  return `
    <section class="trace-section">
      <header class="trace-section-header"><h3>Shopper context</h3><span>session memory</span></header>
      <div class="target-card">
        <span class="target-status">No hidden target</span>
        <h4>${escapeHtml(session.profile.summary || "No purchase profile supplied.")}</h4>
        <div class="target-meta">
          <span>${session.trace.slots?.length || 0} saved constraints</span>
          <span>${session.state.asked?.length || 0} attributes asked</span>
        </div>
      </div>
    </section>`;
}

ui.modeButtons.forEach((button) => {
  button.addEventListener("click", async () => {
    const mode = button.dataset.mode;
    if (mode === store.mode || store.busy) return;
    store.mode = mode;
    ui.modeButtons.forEach((candidate) => {
      const active = candidate.dataset.mode === mode;
      candidate.classList.toggle("is-active", active);
      candidate.setAttribute("aria-selected", String(active));
    });
    await createSession();
  });
});

ui.newSession.addEventListener("click", createSession);
ui.scenarioSelect.addEventListener("change", createSession);
ui.runTurn.addEventListener("click", () => runTurn());
ui.autoPlay.addEventListener("change", () => {
  if (ui.autoPlay.checked && !store.session?.complete) runTurn();
  else window.clearTimeout(store.autoTimer);
});
ui.humanComposer.addEventListener("submit", async (event) => {
  event.preventDefault();
  const message = ui.humanMessage.value.trim();
  if (!message) return;
  ui.humanMessage.value = "";
  await runTurn(message);
  ui.humanMessage.focus();
});
ui.humanMessage.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey) {
    event.preventDefault();
    ui.humanComposer.requestSubmit();
  }
});

start();
