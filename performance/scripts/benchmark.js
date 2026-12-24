import http from "k6/http";
import exec from "k6/execution";
import { check } from "k6";
import { Counter, Rate, Trend } from "k6/metrics";

const pairs = JSON.parse(open("../data/matchups.json"));
const base = __ENV.TARGET;
const workload = __ENV.WORKLOAD;
const scenario = JSON.parse(__ENV.SCENARIO);

const local = /^http:\/\/127\.0\.0\.1:\d{1,5}$/.test(base);
const publicSite = "https://octagonanalytics.denmarkeast.cloudapp.azure.com";
if (!local && !(base === publicSite && __ENV.PUBLIC_RUN === "yes")) {
  throw new Error("Use run.py to select a local or explicitly approved public run.");
}

const validRequests = new Counter("valid_requests");
const invalid = new Rate("invalid_responses");
const wallTime = new Trend("request_wall_ms", true);

const thresholds = {
  invalid_responses: [
    "rate<0.001",
    { threshold: "rate<0.05", abortOnFail: true, delayAbortEval: "5s" },
  ],
  dropped_iterations: ["count==0", { threshold: "count<10", abortOnFail: true }],
  request_wall_ms: [
    "avg<100",
    "p(95)<120",
    { threshold: "p(95)<1000", abortOnFail: true, delayAbortEval: "5s" },
  ],
};

if (scenario.executor === "constant-arrival-rate") {
  const expected = scenario.rate * parseInt(scenario.duration, 10);
  thresholds.valid_requests = ["count>=" + Math.ceil(expected * 0.999)];
}

if (workload === "mixed") {
  for (const endpoint of ["health", "search", "predictions"]) {
    thresholds["request_wall_ms{endpoint:" + endpoint + "}"] = ["p(95)<120"];
    thresholds["invalid_responses{endpoint:" + endpoint + "}"] = ["rate<0.001"];
  }
}

export const options = {
  scenarios: { benchmark: scenario },
  thresholds,
  summaryTrendStats: ["avg", "med", "p(95)", "p(99)", "max"],
  maxRedirects: 0,
};

function validPrediction(body, pair) {
  const a = body.fighter_a_probability;
  const b = body.fighter_b_probability;

  return body.fighter_a.id === pair.fighter_a_id &&
    body.fighter_b.id === pair.fighter_b_id &&
    Number.isFinite(a) && Number.isFinite(b) &&
    a >= 0 && b >= 0 && Math.abs(a + b - 1) < 1e-8 &&
    Object.keys(body.features).length === 48 &&
    body.explanation.contributions.length === 48;
}

function validResponse(response, endpoint, pair) {
  if (response.status !== 200) return false;

  try {
    const body = response.json();
    if (endpoint === "health") return body.status === "ready" && !!body.model_version;
    if (endpoint === "search") return body.items.some(f => f.id === pair.fighter_a_id);
    return validPrediction(body, pair);
  } catch {
    return false;
  }
}

export default function () {
  const index = exec.scenario.iterationInTest;
  let endpoint = workload;
  let pairIndex = index;

  // Six predictions, three searches and one health request per ten arrivals.
  if (workload === "mixed") {
    const slot = index % 10;
    const cycle = Math.floor(index / 10);
    if (slot === 9) {
      endpoint = "health";
    } else if (slot % 3 === 2) {
      endpoint = "search";
      pairIndex = cycle * 3 + Math.floor(slot / 3);
    } else {
      endpoint = "predictions";
      pairIndex = cycle * 6 + slot - Math.floor(slot / 3);
    }
  }

  const pair = pairs[pairIndex % pairs.length];
  const tags = { endpoint };
  const params = { tags: { endpoint, name: endpoint }, timeout: "2s", redirects: 0 };
  let path = "/health";
  let payload = null;

  if (endpoint === "search") {
    path = "/fighters?query=" + encodeURIComponent(pair.names[0]);
  } else if (endpoint === "predictions") {
    path = "/predictions";
    params.headers = { "Content-Type": "application/json" };
    payload = JSON.stringify({ fighter_a_id: pair.fighter_a_id, fighter_b_id: pair.fighter_b_id });
  }

  const start = Date.now();
  const response = http.request(payload ? "POST" : "GET", base + "/api/v1" + path, payload, params);
  wallTime.add(Date.now() - start, tags);

  const ok = check(response, {
    [endpoint + " returned valid data"]: r => validResponse(r, endpoint, pair),
  });
  validRequests.add(ok ? 1 : 0, tags);
  invalid.add(!ok, tags);
}
