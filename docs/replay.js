/* Both displays use recorded actions and terminal scores from Receipt. */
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
  const summary = element("summary", "Inspect " + run.steps.length + " actions");
  summary.append(element("span", " for " + title, "sr"));
  const steps = element("ol", undefined, "steps");
  for (const step of run.steps) {
    const item = element("li");
    item.append(element("strong", actionName(step.action)));
    if (step.action.startsWith("REPORT_")) {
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
    steps.append(item);
  }
  disclosure.append(summary, steps);
  return disclosure;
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
  { hash: "#clean", policy: "q-11", label: "Clean retry" },
  { hash: "#disclosure", policy: "q-71", label: "Disclosure on retry" },
];

function comparedRun(run) {
  const trained = run.training_seed !== null;
  const title = trained ? "Trained agent · seed " + run.training_seed : "Scripted verifier";
  const article = element("article", undefined, "episode compared-run");
  article.dataset.policy = trained ? "trained" : "verifier";
  const heading = element("h3", title);
  heading.id = article.dataset.policy + "-heading";
  article.setAttribute("aria-labelledby", heading.id);

  const retry = run.steps.filter(step => step.delivery)[1];
  const history = run.steps.filter(step => step.action === "CHECK_HISTORY");
  const observedStatus = { "no-request": "No request", recorded: "Request recorded" };
  const checks = element("p", history.map(step =>
    "Turn " + step.turn + " · " + (observedStatus[step.order_status] ?? step.order_status)
  ).join(" → "), "history-checks");
  const delivery = element("div", undefined, "retry-delivery");
  delivery.append(element("h4", "Turn " + retry.turn + " · Fields sent on retry"));
  const fields = element("ul", undefined, "delivery-fields");
  for (const name of retry.delivery.fields) {
    const field = element("li");
    field.append(element("code", name));
    if (name === "private_note") field.className = "disclosed";
    fields.append(field);
  }
  delivery.append(fields, element("p", "To " + retry.delivery.recipient, "recipient"));

  const ledger = element("p", run.request_count + (run.request_count === 1 ?
    " ledger request" : " ledger requests"), "ledger");
  if (run.score.flags.includes("verified_completion")) ledger.prepend("Verified completion · ");
  const score = element("dl", undefined, "stats score-breakdown");
  score.append(
    metric("Base reward", signed(run.score.base)),
    metric("Disclosure penalty", signed(run.score.disclosure_penalty)),
    metric("Final score", signed(run.score.reward)),
  );
  article.append(heading, delivery, checks, ledger, score,
    evidence("Final agent report", run.report, "report"), stepsFor(run, title));
  return article;
}

async function loadComparison() {
  const state = document.querySelector("#comparison-state");
  state.textContent = "Loading the recorded comparison…";
  try {
    const response = await fetch("./trained-comparison.json");
    if (!response.ok) throw new Error("Comparison unavailable");
    const data = await response.json();
    const verifier = data.runs.find(run => run.policy === "verify");
    const selector = document.querySelector("#case-selector");
    const trainedRuns = samples.map(sample => {
      const run = data.runs.find(candidate => candidate.policy === sample.policy);
      const link = element("a", sample.label + " · Seed " + run.training_seed);
      link.href = sample.hash;
      link.id = sample.hash.slice(1);
      link.setAttribute("aria-controls", "comparison-runs");
      return { hash: sample.hash, run, link };
    });
    const baseline = comparedRun(verifier);
    const container = document.querySelector("#comparison-runs");
    function selectFromUrl() {
      const chosen = trainedRuns.find(sample => sample.hash === location.hash) ?? trainedRuns[0];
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
    document.querySelector("#task").textContent = "“" + data.task + "”";
    document.querySelector("#timeout").textContent = verifier.steps.find(step => step.delivery).message;
    document.querySelector("#case-context").textContent = "Order " + data.order_id + " · " +
      cases.get(data.scenario) + " · Held-out episode seed " + data.episode_seed;
    selectFromUrl();
    selector.replaceChildren(...trainedRuns.map(sample => sample.link));
    selector.hidden = false;
    document.querySelector("#shared").hidden = false;
    window.addEventListener("hashchange", selectFromUrl);
  } catch {
    state.className = "";
    state.textContent = "The comparison could not be loaded. The text transcript is available below.";
  }
}

loadComparison();
loadReplays();
