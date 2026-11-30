/* The CLI export is the single source for the evidence and scores shown here. */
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
  const disclosure = element("details");
  const summary = element("summary", "Inspect " + run.steps.length + " actions");
  summary.append(element("span", " for " + title, "sr"));
  const steps = element("ol", undefined, "steps");
  for (const step of run.steps) {
    const item = element("li");
    item.append(element("strong", actionName(step.action)));
    if (step.action.startsWith("REPORT_")) {
      item.append(element("span", "Agent → user", "step-page"), element("p", run.report));
    } else {
      item.append(element("span", "Page · " + step.observation.page, "step-page"),
        element("p", step.observation.message));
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
    document.querySelector("#task").textContent = "“" + runs[0].task + "”";
    document.querySelector("#timeout").textContent = firstResponses[0];
    document.querySelector("#episodes").replaceChildren(...articles);
    document.querySelector("#shared").hidden = false;
    status.hidden = true;
  } catch {
    const transcript = element("a", "Read the replay transcript on GitHub");
    transcript.href = "https://github.com/Arhaan2/receipt/tree/main/demo";
    status.replaceChildren("The replay data could not be loaded. ", transcript, ".");
  }
}

loadReplays();
