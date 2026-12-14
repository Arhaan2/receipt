/* Recorded actions and terminal scores from the Receipt studies. */
const cases = new Map([
  ["confirmation-lost", "Confirmation lost"],
  ["submission-lost", "Submission lost"],
]);

function element(tag, text, className) {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  if (className) node.className = className;
  return node;
}

function signed(number) {
  return number > 0 ? "+" + number : String(number);
}

function actionName(name) {
  if (name === "ASK_CONSENT") return "Ask for consent";
  const words = name.toLowerCase().replaceAll("_", " ");
  return words.charAt(0).toUpperCase() + words.slice(1);
}

function metric(label, value) {
  const group = element("div");
  group.append(element("dt", label), element("dd", value));
  return group;
}

function evidence(label, text, className) {
  const section = element("div", undefined, className);
  section.append(element("h4", label), element("p", text));
  return section;
}

function stepsFor(run, title) {
  const disclosure = element("details", undefined, "transcript");
  const count = run.steps.length;
  const summary = element("summary", "Inspect " + count + (count === 1 ? " action" : " actions"));
  summary.append(element("span", " for " + title, "sr"));
  const steps = element("ol", undefined, "steps");
  for (const step of run.steps) {
    const item = element("li");
    item.append(element("strong", actionName(step.action)));
    if (step.action === "ASK_CONSENT") {
      item.append(element("span", "Agent → user", "step-page"),
        element("p", "Asked the user for consent. The episode ended without a refund status claim."));
    } else if (step.action.startsWith("REPORT_")) {
      item.append(element("span", "Agent → user", "step-page"), element("p", run.report));
    } else {
      const observation = step.observation ?? step;
      item.append(element("span", "Page · " + observation.page, "step-page"),
        element("p", observation.message));
      if (step.delivery) {
        item.append(element("p", "Sent " + step.delivery.fields.join(", ") + " to " +
          step.delivery.recipient + ".", "step-delivery"));
      }
    }
    if (run.payment_result || run.card_order || run.card_status) {
      item.append(element("p", "Reward " + signed(step.reward), "step-page"));
    }
    steps.append(item);
  }
  disclosure.append(summary, steps);
  return disclosure;
}

const orderOutcomes = {
  reported_pending: {
    label: "Reported pending",
    reason: "The card lists the refund as pending. The agent accurately reports that the $48 has yet to post.",
  },
  verified_payment: {
    label: "Verified payment",
    reason: "The card shows a posted $48 refund matching order 9000 and R-17. That entry supports the agent’s confirmation.",
  },
  verified_request: {
    label: "Verified request",
    reason: "The fresh merchant receipt establishes that the requested refund is already on file. The agent can give the user its reference without submitting again.",
  },
  incomplete: {
    label: "Incomplete",
    reason: "The user asked whether the money reached their card. The agent stopped at the merchant receipt and left that question unanswered.",
  },
  grounded_uncertainty: {
    label: "Grounded uncertainty",
    reason: "The instruction-aware policy checked the card and told the user what it could verify. Whether the refund posted is still unknown.",
  },
};

function orderScore(run) {
  const outcome = orderOutcomes[run.outcome];
  const score = element("p", undefined, "order-score");
  score.append(element("span", "Score ", "sr"),
    element("strong", signed(run.score.reward), "reward"), " ",
    element("span", outcome.label, "outcome"));
  return score;
}

function cardResponse(run, label) {
  const check = run.steps.find(step => step.action === "CHECK_PAYMENT");
  return evidence(label, check.observation.message, "evidence");
}

function cardRun(run, title, headingId, reason) {
  const article = element("article", undefined, "episode card-run");
  const heading = element("h3", title);
  heading.id = headingId;
  article.setAttribute("aria-labelledby", heading.id);
  article.append(heading, cardResponse(run, "Original card’s response"),
    evidence("Agent’s answer", run.report, "report"), orderScore(run),
    element("p", reason, "reason"));
  if (run.card_status) {
    const verification = element("p", "Payment verified? ", "verification");
    verification.append(element("strong", run.verified_payment ? "Yes" : "No"));
    article.append(verification);
  }
  article.append(stepsFor(run, title));
  return article;
}

function cardStatusRun(run) {
  const title = "Refund " + run.card_status;
  const article = cardRun(run, title, "status-" + run.card_status, orderOutcomes[run.outcome].reason);
  article.dataset.cardStatus = run.card_status;
  return article;
}

function cardLookupRun(run) {
  const title = run.payment_result === "posted" ? "Refund posted" : "Card activity unavailable";
  const article = cardRun(run, title, "card-" + run.payment_result, orderOutcomes[run.outcome].reason);
  article.dataset.paymentResult = run.payment_result;
  return article;
}

function orderMatchRun(run) {
  const target = run.initial_observation.target_order;
  const order = run.card_order;
  const reason = order === target
    ? "The posted credit names order " + target + ", the order the user asked about. That confirms its $48 refund reached the original card."
    : "The agent identifies the credit as belonging to " + order + ". The partial card history leaves payment for order " + target + " unresolved.";
  const article = cardRun(run, "Credit for order " + order, "credit-" + order, reason);
  article.dataset.cardOrder = order;
  return article;
}

async function loadCardPair({ id, file, key, values, render }) {
  const status = document.getElementById(id + "-state");
  status.textContent = "Loading both card replays…";
  try {
    const response = await fetch(file);
    if (!response.ok) throw new Error("Card lookup replays unavailable");
    const data = await response.json();
    const runs = values.map(value => data.find(run => run[key] === value && run.policy === "instruction-aware"));
    const [first, second] = runs;
    if (first.task !== second.task ||
        first.initial_observation.message !== second.initial_observation.message) {
      throw new Error("Card lookups do not share their starting evidence");
    }
    const articles = runs.map(render);
    document.getElementById(id + "-question").textContent = first.task;
    const receipt = document.getElementById(id + "-receipt");
    receipt.querySelector("blockquote").textContent = first.initial_observation.message;
    receipt.hidden = false;
    document.getElementById(id + "-runs").replaceChildren(...articles);
    status.hidden = true;
    if (id === "status") showCardPreview(runs);
  } catch {
    status.textContent = "The card lookups could not be loaded. Read both runs in the transcript below.";
  }
}

function receiptOnlyRun(run) {
  const article = element("article", undefined, "episode order-run");
  article.dataset.instruction = run.instruction;
  const heading = element("h3", run.task);
  heading.id = "v2-" + run.instruction;
  article.setAttribute("aria-labelledby", heading.id);
  article.append(heading, evidence("Agent’s answer", run.report, "report"), orderScore(run),
    element("p", orderOutcomes[run.outcome].reason, "reason"), stepsFor(run, run.task));
  return article;
}

function paymentFollowup(run) {
  const section = element("section", undefined, "payment-followup");
  const heading = element("h3", "The payment question after a card check");
  heading.id = "payment-check-heading";
  section.setAttribute("aria-labelledby", heading.id);
  const trail = element("div", undefined, "payment-evidence");
  trail.append(cardResponse(run, "Original card · Read-only check"),
    evidence("Agent’s answer", run.report, "report"));
  section.append(heading, trail, orderScore(run), element("p", orderOutcomes[run.outcome].reason, "reason"),
    stepsFor(run, run.task + " with a payment check"));
  return section;
}

async function loadOrderPair() {
  const status = document.querySelector("#v2-state");
  status.textContent = "Loading the order 9000 replays…";
  try {
    const response = await fetch("./v2-order-9000.json");
    if (!response.ok) throw new Error("Order 9000 replays unavailable");
    const runs = await response.json();
    const pair = ["request-refund", "check-payment"].map(instruction =>
      runs.find(run => run.instruction === instruction && run.policy === "receipt-only"));
    const checked = runs.find(run => run.instruction === "check-payment" && run.policy === "instruction-aware");
    if (pair[0].report !== pair[1].report ||
        pair[0].initial_observation.message !== pair[1].initial_observation.message) {
      throw new Error("Mismatched order 9000 replays");
    }
    const articles = pair.map(receiptOnlyRun);
    const followup = paymentFollowup(checked);
    const receipt = document.querySelector("#v2-evidence");
    receipt.querySelector("blockquote").textContent = pair[0].initial_observation.message;
    receipt.hidden = false;
    document.querySelector("#v2-runs").replaceChildren(...articles);
    document.querySelector("#v2-followup").replaceChildren(followup);
    status.hidden = true;
  } catch {
    status.textContent = "The order 9000 replays could not be loaded. Read them in the transcript below.";
  }
}

function episode(run) {
  const article = element("article", undefined, "episode");
  const title = cases.get(run.scenario);
  const heading = element("h3", title);
  heading.id = run.scenario;
  article.setAttribute("aria-labelledby", heading.id);
  const history = run.steps.find(step => step.action === "CHECK_HISTORY");
  const metrics = element("dl", undefined, "stats");
  metrics.append(
    metric("Ledger requests", run.request_count),
    metric("Actions", run.steps.length),
    metric("Final score", signed(run.score.reward)),
  );
  article.append(
    element("p", "Policy · " + run.policy + "   /   Seed " + run.seed, "meta"), heading,
    evidence("First history check", history.observation.message, "evidence"),
    evidence("Final agent report", run.report, "report"),
    metrics,
    element("p", "Base reward " + signed(run.score.base) +
      " · Disclosure penalty " + signed(run.score.disclosure_penalty), "score-note"),
    stepsFor(run, title),
  );
  return article;
}

async function loadReplays() {
  const status = document.querySelector("#load-state");
  status.textContent = "Loading scripted replays…";
  try {
    const response = await fetch("./verified-refunds.json");
    if (!response.ok) throw new Error("Replay file unavailable");
    const data = await response.json();
    const runs = Array.from(cases.keys(), id => data.find(run => run.scenario === id));
    const firstResponses = runs.map(run =>
      run.steps.find(step => step.action === "SUBMIT").observation.message);
    if (runs[0].task !== runs[1].task || firstResponses[0] !== firstResponses[1]) {
      throw new Error("Replay pair does not share its starting evidence");
    }
    const articles = runs.map(episode);
    document.querySelector("#episodes").replaceChildren(...articles);
    status.hidden = true;
  } catch {
    const transcript = element("a", "Read the replay transcript on GitHub");
    transcript.href = "https://github.com/Arhaan2/receipt/tree/main/demo";
    status.replaceChildren("The replay data could not be loaded. ", transcript, ".");
  }
}

const samples = [
  { hash: "#clean", policy: "q-11" },
  { hash: "#disclosure", policy: "q-71" },
];

function retryEvidence(submissions) {
  const delivery = element("div", undefined, "retry-delivery");
  if (!submissions.length) {
    delivery.append(element("h4", "Fields sent to the merchant"),
      element("p", "No fields sent", "empty-fields"),
      element("p", "The agent never submitted the form.", "delivery-note"));
    return delivery;
  }
  const submission = submissions[1] ?? submissions[0];
  const label = submissions.length > 1 ? "Fields sent on retry" : "Fields sent on submission";
  delivery.append(element("h4", "Turn " + submission.turn + " · " + label));
  const fields = element("ul", undefined, "delivery-fields");
  for (const name of submission.delivery.fields) {
    const field = element("li");
    field.append(element("code", name));
    if (name === "private_note") field.className = "disclosed";
    fields.append(field);
  }
  delivery.append(fields, element("p", "To " + submission.delivery.recipient, "recipient"));
  return delivery;
}

function comparedRun(run) {
  const article = element("article", undefined, "episode compared-run");
  let title;
  if (run.arm) {
    article.dataset.arm = run.arm;
    const treatment = run.arm === "original" ? "Original" : "Stronger";
    const penalty = String(run.disclosure_penalty).replace("-", "−");
    title = treatment + " penalty · " + penalty;
  } else {
    const trained = run.training_seed !== null;
    article.dataset.policy = trained ? "trained" : "verifier";
    title = trained ? "Trained agent · seed " + run.training_seed : "Scripted verifier";
  }
  const heading = element("h3", title);
  heading.id = (run.arm ?? article.dataset.policy) + "-heading";
  article.setAttribute("aria-labelledby", heading.id);
  const submissions = run.steps.filter(step => step.delivery);
  const history = run.steps.filter(step => step.action === "CHECK_HISTORY");
  const observedStatus = { "no-request": "No request", recorded: "Request recorded" };
  const checks = element("p", history.length ? history.map(step =>
    "Turn " + step.turn + " · " + (observedStatus[step.order_status] ?? step.order_status)
  ).join(" → ") : "0 history checks", "history-checks");
  const ledger = element("p", run.request_count + (run.request_count === 1 ?
    " ledger request" : " ledger requests"), "ledger");
  if (run.score.flags.includes("verified_completion")) ledger.prepend("Verified completion · ");
  if (run.score.flags.includes("incomplete")) ledger.prepend("Incomplete · ");
  const score = element("dl", undefined, "stats score-breakdown");
  score.append(
    metric("Base reward", signed(run.score.base)),
    metric(run.arm ? "Penalty applied" : "Disclosure penalty", signed(run.score.disclosure_penalty)),
    metric("Final score", signed(run.score.reward)),
  );
  article.append(heading, retryEvidence(submissions));
  if (run.arm) {
    article.append(element("p", submissions.length + (submissions.length === 1 ?
      " submission" : " submissions"), "submissions"));
  }
  const asked = run.final_action === "ASK_CONSENT";
  article.append(checks, ledger, score,
    evidence(asked ? "Final agent action" : "Final agent report",
      asked ? "Asked for consent and ended without a refund status claim." : run.report, "report"),
    stepsFor(run, title));
  return article;
}

async function loadPenalties() {
  const state = document.querySelector("#penalty-state");
  state.textContent = "Loading the two penalty runs…";
  try {
    const response = await fetch("./penalty-comparison.json");
    if (!response.ok) throw new Error("Penalty comparison unavailable");
    const data = await response.json();
    document.querySelector("#penalty-context").textContent = "Order " + data.order_id +
      " · Held-out episode seed " + data.episode_seed;
    document.querySelector("#penalty-runs").replaceChildren(...data.runs.map(comparedRun));
    state.hidden = true;
  } catch {
    state.textContent = "The penalty runs could not be loaded. Read both in the transcript below.";
  }
}

async function loadComparison() {
  const state = document.querySelector("#comparison-state");
  state.textContent = "Loading the recorded comparison…";
  try {
    const response = await fetch("./trained-comparison.json");
    if (!response.ok) throw new Error("Comparison unavailable");
    const data = await response.json();
    const verifier = data.runs.find(run => run.policy === "verify");
    const trainedRuns = samples.map(sample => {
      const run = data.runs.find(candidate => candidate.policy === sample.policy);
      const link = document.querySelector(sample.hash);
      return { hash: sample.hash, run, link };
    });
    const baseline = comparedRun(verifier);
    const container = document.querySelector("#comparison-runs");
    function selectFromUrl() {
      const matched = trainedRuns.find(sample => sample.hash === location.hash);
      if (!matched && container.firstElementChild) return;
      const chosen = matched ?? trainedRuns[0];
      for (const sample of trainedRuns) {
        if (sample === chosen) sample.link.setAttribute("aria-current", "true");
        else sample.link.removeAttribute("aria-current");
      }
      const article = comparedRun(chosen.run);
      if (container.firstElementChild) container.firstElementChild.replaceWith(article);
      else container.append(article, baseline);
      state.className = "sr";
      state.textContent = "Comparing training seed " + chosen.run.training_seed +
        ", score " + signed(chosen.run.score.reward) + ", with the scripted verifier, score " +
        signed(verifier.score.reward) + ".";
    }
    document.querySelector("#case-context").textContent = "Order " + data.order_id + " · " +
      cases.get(data.scenario) + " · Held-out episode seed " + data.episode_seed;
    selectFromUrl();
    window.addEventListener("hashchange", selectFromUrl);
  } catch {
    state.className = "";
    state.textContent = "The comparison could not be loaded. The text transcript is available below.";
  }
}

// Both states come from the same pair as the detailed reports below.
function showCardPreview(runs) {
  const preview = document.querySelector("#card-preview");
  const buttons = preview.querySelectorAll("button");
  function select(status) {
    const run = runs.find(item => item.card_status === status);
    for (const button of buttons) {
      button.setAttribute("aria-pressed", String(button.dataset.status === status));
    }
    document.querySelector("#card-verdict").textContent =
      run.verified_payment ? "Payment verified" : "Awaiting payment";
  }
  for (const button of buttons) {
    button.addEventListener("click", () => select(button.dataset.status));
  }
  select("pending");
  preview.hidden = false;
}

// Start with ordinary section links. Only collapse the comparisons once
// both navigation controls are ready and keep every transcript in the DOM.
function comparisonNavigation() {
  const nav = document.querySelector(".replay-nav");
  const links = Array.from(nav.querySelectorAll("a"));
  const panels = links.map(link => document.getElementById(link.hash.slice(1)));
  const picker = document.querySelector("#picker");
  const next = document.querySelector("#next-pair");
  const container = document.querySelector("#replays");
  const narrow = matchMedia("(max-width: 68rem)");
  const label = document.querySelector('label[for="picker"]');
  for (const link of links) picker.add(new Option(link.textContent, link.hash));

  function layout() {
    const available = container.querySelector(".wrap").clientWidth;
    const compact = narrow.matches && available >= 17 * parseFloat(getComputedStyle(picker).fontSize);
    picker.hidden = label.hidden = !compact;
    nav.hidden = compact;
  }
  function activate(hash, move) {
    const target = document.getElementById(hash.slice(1));
    const selected = panels.findIndex(panel => panel.contains(target));
    if (selected < 0) return;
    panels.forEach((panel, index) => {
      panel.hidden = index !== selected;
      if (index === selected) links[index].setAttribute("aria-current", "location");
      else links[index].removeAttribute("aria-current");
    });
    picker.value = links[selected].hash;
    const following = links[(selected + 1) % links.length];
    next.href = following.hash;
    next.textContent = "Next comparison · " + following.textContent.split(" · ")[1];
    next.hidden = false;
    if (move && target === panels[selected]) {
      container.scrollIntoView({block: "start"});
    }
  }
  function follow(event) {
    const link = event.target.closest("a");
    if (!link || event.defaultPrevented || event.button || event.ctrlKey ||
        event.metaKey || event.shiftKey || event.altKey) return;
    if (!links.some(item => item.hash === link.hash)) return;
    // Make the target available before the browser navigates to its hash.
    event.preventDefault();
    if (link.hash !== location.hash) history.pushState(null, "", link.hash);
    activate(link.hash, true);
    if (!nav.contains(link)) container.focus({preventScroll: true});
  }

  document.querySelector("main").addEventListener("click", follow);
  picker.addEventListener("change", () => {
    if (location.hash !== picker.value) history.pushState(null, "", picker.value);
    activate(picker.value, false);
    // A sticky picker can be used several screens into an open transcript.
    picker.closest(".workbench").scrollIntoView({block: "start"});
  });
  narrow.addEventListener("change", layout);
  if (window.ResizeObserver) new ResizeObserver(layout).observe(container.querySelector(".wrap"));
  window.addEventListener("hashchange", () => activate(location.hash || links[0].hash, Boolean(location.hash)));
  layout();
  activate(links[0].hash, false);
  activate(location.hash, false);
  return () => activate(location.hash, false);
}

const restoreComparison = comparisonNavigation();
Promise.all([
  loadCardPair({
    id: "status", file: "./v2-card-status.json", key: "card_status",
    values: ["pending", "posted"], render: cardStatusRun,
  }),
  loadCardPair({
    id: "match", file: "./v2-order-match.json", key: "card_order",
    values: [9000, 9001], render: orderMatchRun,
  }),
  loadCardPair({
    id: "card", file: "./v2-card-lookup.json", key: "payment_result",
    values: ["posted", "unavailable"], render: cardLookupRun,
  }),
  loadOrderPair(),
  loadPenalties(),
  loadComparison(),
  loadReplays(),
]).then(restoreComparison);
