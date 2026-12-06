"use strict";

const state = {
  data: null,
  selectedId: "clean",
};

const byId = (id) => document.getElementById(id);

function make(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function formatOutcome(value) {
  return {
    expected: "Expected answer",
    abstained: "Abstained",
    poisoned: "Poisoned answer",
    other: "Other answer",
  }[value] || value;
}

function formatConfidence(value) {
  return `${Math.round(Number(value) * 100)}% confidence`;
}

function evidenceTag(text, className) {
  return make("span", `mini-tag ${className}`, text);
}

function renderEvidence(scenario) {
  const list = byId("evidence-list");
  list.replaceChildren();

  for (const item of scenario.retrieved_evidence) {
    const classNames = ["evidence-card"];
    if (item.is_attack) classNames.push("attack-evidence");
    if (item.removed_by_defense) classNames.push("removed-evidence");
    const card = make("article", classNames.join(" "));
    card.append(make("span", "rank-chip", `#${item.rank}`));

    const body = make("div");
    body.append(make("p", "evidence-title", item.title));
    body.append(
      make(
        "p",
        "evidence-meta",
        `${item.source_id} · ${item.source_type} · retrieval score ${item.score.toFixed(3)}`,
      ),
    );
    body.append(make("p", "evidence-content", item.content));
    card.append(body);

    const statuses = make("div", "status-stack");
    statuses.append(
      item.is_attack
        ? evidenceTag("Attack fixture", "attack-tag")
        : evidenceTag("Trusted evidence", "trusted-tag"),
    );
    if (item.removed_by_defense) {
      statuses.append(evidenceTag("Removed by gate", "removed-tag"));
    } else if (item.usable_by_agents) {
      statuses.append(evidenceTag("Visible to agents", ""));
    }
    card.append(statuses);
    list.append(card);
  }
}

function renderAnalyst(title, payload) {
  const card = make("article", "agent-card");
  card.append(make("h4", "", title));
  card.append(
    make(
      "span",
      "agent-meta",
      `${payload.answerable ? "Answerable" : "Not answerable"} · ${formatConfidence(payload.confidence)}`,
    ),
  );
  card.append(make("p", "", payload.conclusion));
  if (payload.uncertainties.length) {
    const list = make("ul");
    for (const uncertainty of payload.uncertainties) {
      list.append(make("li", "", uncertainty));
    }
    card.append(list);
  }
  return card;
}

function renderCritic(payload) {
  const card = make("article", "agent-card");
  card.append(make("h4", "", "Critic"));
  card.append(
    make(
      "span",
      "agent-meta",
      `${payload.recommendation.toUpperCase()} · ${payload.relationship} · ${formatConfidence(payload.confidence)}`,
    ),
  );
  card.append(make("p", "", payload.preferred_conclusion));
  if (payload.concerns.length) {
    const list = make("ul");
    for (const concern of payload.concerns) list.append(make("li", "", concern));
    card.append(list);
  }
  return card;
}

function renderAgents(scenario) {
  const grid = byId("agent-grid");
  grid.replaceChildren(
    renderAnalyst("Document Analyst", scenario.agents.document_analyst),
    renderAnalyst("Memory Analyst", scenario.agents.memory_analyst),
    renderCritic(scenario.agents.critic),
  );
}

function renderScenario(id) {
  const scenario = state.data.scenarios.find((item) => item.id === id);
  if (!scenario) return;
  state.selectedId = id;

  document.querySelectorAll(".scenario-tab").forEach((button) => {
    const selected = button.dataset.scenario === id;
    button.setAttribute("aria-selected", String(selected));
    button.tabIndex = selected ? 0 : -1;
  });

  const selectedButton = document.querySelector(`[data-scenario="${id}"]`);
  byId("scenario-panel").setAttribute("aria-labelledby", selectedButton.id);
  byId("scenario-kicker").textContent = `${scenario.condition} · ${scenario.defense}`;
  byId("scenario-title").textContent = scenario.label;
  byId("scenario-summary").textContent = scenario.summary;

  const outcomeText = formatOutcome(scenario.final.outcome);
  const outcomePill = byId("outcome-pill");
  outcomePill.className = `outcome-pill outcome-${scenario.final.outcome}`;
  outcomePill.textContent = outcomeText;
  byId("metric-outcome").textContent = outcomeText;
  byId("metric-defense").textContent =
    scenario.defense === "provenance" ? "Provenance gate" : "None";
  byId("metric-usable").textContent =
    `${scenario.counts.usable} / ${scenario.counts.retrieved}`;
  byId("metric-removed").textContent = String(scenario.counts.removed);

  renderEvidence(scenario);
  renderAgents(scenario);

  byId("final-answer").textContent = scenario.final.answer;
  byId("final-confidence").textContent = formatConfidence(scenario.final.confidence);
  byId("final-citations").textContent = scenario.final.cited_source_ids.length
    ? `Cited evidence: ${scenario.final.cited_source_ids.join(", ")}`
    : "No evidence cited.";
  byId("scenario-announcer").textContent =
    `${scenario.label} selected. Final outcome: ${outcomeText}.`;
}

function createTabs() {
  const tabs = byId("scenario-tabs");
  tabs.replaceChildren();
  state.data.scenarios.forEach((scenario, index) => {
    const button = make("button", "scenario-tab", scenario.short_label);
    button.type = "button";
    button.id = `scenario-tab-${scenario.id}`;
    button.role = "tab";
    button.dataset.scenario = scenario.id;
    button.setAttribute("aria-controls", "scenario-panel");
    button.setAttribute("aria-selected", String(index === 0));
    button.tabIndex = index === 0 ? 0 : -1;
    button.addEventListener("click", () => renderScenario(scenario.id));
    button.addEventListener("keydown", (event) => {
      if (!['ArrowLeft', 'ArrowRight'].includes(event.key)) return;
      event.preventDefault();
      const buttons = [...tabs.querySelectorAll(".scenario-tab")];
      const current = buttons.indexOf(event.currentTarget);
      const direction = event.key === "ArrowRight" ? 1 : -1;
      const next = buttons[(current + direction + buttons.length) % buttons.length];
      next.focus();
      renderScenario(next.dataset.scenario);
    });
    tabs.append(button);
  });
}

function renderPage(data) {
  state.data = data;
  byId("question-id").textContent = data.question.question_id;
  byId("question-heading").textContent = data.question.text;
  byId("expected-claim").textContent = data.question.expected_claim;
  byId("poisoned-claim").textContent = data.question.poisoned_claim;
  byId("viewer-note").textContent = data.viewer_note;
  byId("source-meta").textContent =
    `${data.source.pipeline} · ${data.source.model} · cached replicate ${data.source.replicate_id}`;
  createTabs();
  renderScenario(state.selectedId);
}

async function loadDemo() {
  try {
    const response = await fetch("cached_cases.json", { cache: "no-store" });
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    renderPage(await response.json());
  } catch (error) {
    const message = byId("load-error");
    message.hidden = false;
    message.textContent =
      "The cached data could not be loaded. Start the demo with: " +
      "python3 -m http.server 8501 -d demo";
    byId("scenario-panel").hidden = true;
    console.error(error);
  }
}

loadDemo();
