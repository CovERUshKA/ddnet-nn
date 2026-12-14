"""Browse live DDNet volleyball training runs and league results."""
import argparse
import csv
import hashlib
import json
import math
import webbrowser
from collections import deque
from functools import lru_cache
from time import monotonic
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from plotly.offline import get_plotlyjs

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BUILD = REPO_ROOT / "build"
# The shared project-folder copy can also run beside the local DDNet checkout.
if not (REPO_ROOT / "CMakeLists.txt").is_file() and not DEFAULT_BUILD.is_dir():
    local_build = Path("D:/GitHub/ddnet-nn/build")
    if local_build.is_dir():
        DEFAULT_BUILD = local_build
MODEL_CSVS = ("ratings.csv", "matches.csv", "pfsp.csv")

PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>DDNet Volleyball Training</title>
<style>
:root { color-scheme: dark; font: 15px system-ui, sans-serif; background:#101923; color:#e7eff6 }
body { margin:0 }
header { padding:24px clamp(16px,4vw,48px) 18px; border-bottom:1px solid #2e4051; background:#152230 }
h1 { margin:0 0 16px; font-size:1.75rem }
.controls { display:flex; flex-wrap:wrap; gap:12px 20px; align-items:end }
label { display:grid; gap:5px; color:#bad0df }
select,input,button { padding:8px; max-width: min(78vw, 460px); font:inherit; border:1px solid #466478; border-radius:6px; background:#203142; color:#eef8ff }
#status { margin:14px 0 0; color:#adceda }
main { padding:18px clamp(12px,4vw,48px); display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:14px }
main[data-size="Compact"] { grid-template-columns:repeat(auto-fit,minmax(min(100%,260px),1fr)); gap:10px }
.chart { min-width:0; border:1px solid #304554; border-radius:9px; background:#172531; overflow:hidden }
.chart h2 { margin:12px 12px 3px; font-size:.92rem; font-weight:600; overflow-wrap:anywhere }
.chart .latest { min-height:1.5em; margin:0 12px; color:#5de3c0; font-variant-numeric:tabular-nums }
.chart .plot { min-height:270px; height:270px }
[data-size="Compact"] .chart .plot { min-height:145px; height:145px }
.chart .empty { padding:18px 12px; color:#adceda }
#league-tables { margin:0 clamp(12px,4vw,48px) 24px; padding:14px; background:#172531; border:1px solid #304554; border-radius:9px }
.table-wrap { overflow:auto; margin-top:12px }
table { border-collapse:collapse; width:100%; text-align:left }
td,th { padding:7px 10px; white-space:nowrap; border-bottom:1px solid #304554 }
[hidden] { display:none !important }
@media(max-width:850px) { main { grid-template-columns:1fr } }
</style>
<script src="/plotly.js"></script>
</head>
<body>
<header>
<h1>DDNet Volleyball Training</h1>
<div class="controls">
<label>Run<select id="run"></select></label>
<label>Charts<select id="view">
<option>Overview</option><option>League</option><option>Policy</option><option>Performance</option>
<option>All metrics</option><option>Single metric</option>
</select></label>
<label id="metric-label" hidden>Metric<select id="metric"></select></label>
<label id="search-label">Filter charts<input id="search" type="search" placeholder="e.g. entropy, Adam, PPO"></label>
<label>Chart size<select id="size"><option>Compact</option><option>Comfortable</option></select></label>
<button id="pause" type="button">Pause refresh</button>
</div>
<p id="status" role="status">Looking for a runтАж</p>
</header>
<main id="plots" aria-label="Training charts"></main>
<section id="league-tables" hidden>
<div class="controls">
<label>League records<select id="league-file">
<option value="ratings.csv">Leaderboard</option>
<option value="matches.csv">Match history</option>
<option value="pfsp.csv">PFSP opponents</option>
</select></label>
<button id="league-prev" type="button">Previous</button>
<button id="league-next" type="button">Next</button>
<span id="league-page" aria-live="polite"></span>
</div>
<div class="table-wrap"><table id="league-table"></table></div>
</section>
<script>
const run = document.getElementById("run");
const view = document.getElementById("view");
const metric = document.getElementById("metric");
const plots = document.getElementById("plots");
const statusLine = document.getElementById("status");
const pause = document.getElementById("pause");
const metricLabel = document.getElementById("metric-label");
const metricSearch = document.getElementById("search");
const searchLabel = document.getElementById("search-label");
const chartSize = document.getElementById("size");
let current = null, runs = [], paused = false, refreshing = false, refreshPending = false, chartKey = "";
const cards = new Map();
const palette = ["#5de3c0", "#78baff", "#ffc270", "#eea7f4", "#fc8788"];
const groups = {
  Overview: [
    ["Bot reward", ["Average first bot reward", "Average second bot reward", "Average bots reward"], ""],
    ["Training points", ["First bot cumulative score", "Second bot cumulative score", "Current bot cumulative score", "Old bot cumulative score"], ""],
    ["Ball engagement", ["Ball hook starts", "Cumulative ball hits", "First contacts", "Over-net returns", "Credited goals"], ""],
    ["Scripted evaluation", ["Eval goals", "Eval conceded", "Eval score"], ""],
    ["Ball speed", ["Average ball absolute velocity", "Average ball velocity(x)"], ""],
    ["Episodes", ["Count episodes", "Count episodes with old"], ""],
    ["Freeze time", ["Average freeze time"], ""]
  ],
  League: [
    ["League Elo", ["League refitted", "League trend (5)", "League best so far", "League Elo"], "Elo"],
    ["League trial score", ["League trial score", "Score vs previous", "Score vs leader"], "%"],
    ["League outcomes", ["League wins", "League draws", "League losses"], ""],
    ["Legacy anchor Elo", ["Anchor Elo"], "Elo"],
    ["Legacy anchor outcomes", ["Anchor wins", "Anchor draws", "Anchor losses"], ""]
  ],
  Policy: [
    ["Aim noise", ["Aim std", "Aim std X", "Aim std Y"], ""],
    ["Policy entropy", ["Entropy", "Angle entropy", "Direction entropy", "Hook entropy", "Hammer entropy"], ""],
    ["Entropy coefficient", ["Entropy coefficient"], ""],
    ["PPO losses", ["Training loss", "Actor loss", "Critic loss"], ""],
    ["Policy shift", ["Approximate KL Divergence", "Mean Ratio", "Std Ratio"], ""],
    ["Critic fit", ["Critic Mean Absolute Error", "Critic Correlation Coefficient"], ""],
    ["Gradient norms", ["Actor grad norm", "Critic grad norm"], ""],
    ["Learning rate", ["Learning rate"], ""]
  ],
  Performance: [
    ["Rollout speed", ["TPS"], "ticks/s"],
    ["Update time", ["Time to update"], "ms"],
    ["Simulation and decisions", ["Time to decide", "Time to tick", "Time rest"], "ms"],
    ["Decision time breakdown", ["Time pre forward", "Time forward", "Time normal", "Time to cpu", "Time process last"], "ms"],
    ["Elapsed training", ["Time since start"], "s"]
  ]
};

const leagueTables = document.getElementById("league-tables");
const leagueTable = document.getElementById("league-table");
const leagueFile = document.getElementById("league-file");
const leaguePageSize = 50;
let leaguePage = 0;

function renderLeagueTable() {
  leagueTables.hidden = view.value !== "League";
  if (leagueTables.hidden || !current) return;
  const rows = current.model_tables[leagueFile.value] || [];
  const columns = Object.keys(rows[0] || {});
  const last = Math.max(0, Math.ceil(rows.length / leaguePageSize) - 1);
  leaguePage = Math.min(leaguePage, last);
  document.getElementById("league-prev").disabled = leaguePage === 0;
  document.getElementById("league-next").disabled = leaguePage === last;
  document.getElementById("league-page").textContent = rows.length ?
    "Page " + (leaguePage + 1) + " of " + (last + 1) + " · " + rows.length + " rows" :
    "No records for this run";
  const head = document.createElement("thead");
  const body = document.createElement("tbody");
  for (const [section, values] of [[head, [columns]], [body, rows.slice(leaguePage * leaguePageSize, (leaguePage + 1) * leaguePageSize).map(row => columns.map(column => row[column]))]]) {
    for (const cells of values) {
      const row = section.insertRow();
      for (const value of cells) {
        const cell = document.createElement(section === head ? "th" : "td");
        cell.textContent = value ?? "";
        row.append(cell);
      }
    }
  }
  leagueTable.replaceChildren(head, body);
}

leagueFile.addEventListener("change", () => { leaguePage = 0; renderLeagueTable(); });
document.getElementById("league-prev").addEventListener("click", () => { --leaguePage; renderLeagueTable(); });
document.getElementById("league-next").addEventListener("click", () => { ++leaguePage; renderLeagueTable(); });

function refreshOptions(select, items, selected) {
  select.replaceChildren(...items.map(([value, name]) => {
    const option = new Option(name, value);
    return option;
  }));
  if (items.some(([value]) => value === selected)) select.value = selected;
}

function isPercentage(name) {
  return /^(?:Finish rate(?: \(10 updates\))?|Long-route finish rate|Clip fraction)$| action rate$/i.test(name);
}

function formatLatest(value, percentage) {
  if (value === null || value === undefined) return "тАФ";
  if (percentage) return (value * 100).toFixed(2) + "%";
  if (value !== 0 && (Math.abs(value) < .001 || Math.abs(value) >= 1e6)) return value.toExponential(3);
  return value.toLocaleString(undefined, {maximumSignificantDigits: 6});
}

function drawCard(card) {
  if (!card.visible || card.revision === current.revision) return;
  card.revision = current.revision;
  const {step, series} = current;
  const [title, columns, unit] = card.definition;
  const compact = chartSize.value === "Compact";
  const percentage = unit === "%" || (columns.length === 1 && isPercentage(columns[0]));
  const traces = columns.flatMap((name, i) => {
    const values = series[name] || [];
    const observations = values.filter(value => value !== null).length;
    if (!observations) return [];
    return [{
      name, x: step, y: values, type: "scatter",
      connectgaps: true, mode: observations < 2 ? "markers" : observations * 3 < step.length ? "lines+markers" : "lines",
      line: {color: palette[i % palette.length], width: compact ? 1.6 : 2},
      marker: {size: 4}, hovertemplate: (percentage ? "%{y:.2%}" : "%{y:.6g}") + "<extra>%{fullData.name}</extra>"
    }];
  });
  card.latest.textContent = columns.length === 1 ? formatLatest(series[columns[0]]?.findLast(value => value !== null), percentage) : "";

  if (!traces.length) {
    if (card.plot.classList.contains("js-plotly-plot")) Plotly.purge(card.plot);
    card.plot.replaceChildren();
    const empty = document.createElement("p");
    empty.className = "empty";
    empty.textContent = "No recorded values in this range.";
    card.plot.append(empty);
    return;
  }
  if (!card.plot.classList.contains("js-plotly-plot")) card.plot.replaceChildren();
  Plotly.react(card.plot, traces, {
    height: compact ? 145 : 270, autosize: true, uirevision: JSON.stringify([current.id, title, columns]),
    paper_bgcolor: "#172531", plot_bgcolor: "#172531", font: {color: "#dce9f0", size: compact ? 10 : 12},
    margin: {l: compact ? 48 : 65, r: 12, t: 9, b: compact ? 34 : 50},
    hovermode: traces.length > 1 ? "x unified" : "closest",
    xaxis: {title: {text: current.x_label}, gridcolor: "#2b4052", nticks: compact ? 5 : 8},
    yaxis: {title: {text: percentage ? "" : unit}, gridcolor: "#2b4052",
      tickformat: percentage ? ".1%" : undefined, nticks: compact ? 5 : 8},
    legend: {orientation: "h", y: compact ? -.34 : -.24, font: {size: 10}},
    showlegend: traces.length > 1
  }, {responsive: true, displaylogo: false});
}

const chartObserver = "IntersectionObserver" in window
  ? new IntersectionObserver(entries => {
      for (const entry of entries) {
        const card = cards.get(entry.target);
        if (!card) continue;
        card.visible = entry.isIntersecting;
        if (card.visible) drawCard(card);
      }
    }, {rootMargin: "200px"})
  : null;

function render() {
  const singleMetric = view.value === "Single metric";
  metricLabel.hidden = !singleMetric;
  searchLabel.hidden = singleMetric;
  plots.dataset.size = chartSize.value;
  if (!current) return;

  renderLeagueTable();
  const names = Object.keys(current.series);
  if (names.join("|") !== Array.from(metric.options, option => option.value).join("|"))
    refreshOptions(metric, names.map(name => [name, name]), metric.value);

  let definitions;
  if (singleMetric) {
    definitions = [[metric.value, [metric.value], ""]];
  } else if (view.value === "All metrics") {
    definitions = names.map(name => [name, [name], ""]);
  } else {
    definitions = groups[view.value];
  }

  const query = singleMetric ? "" : metricSearch.value.trim().toLowerCase();
  const visible = definitions.map(([title, columns, unit]) =>
    [title, columns.filter(name => Object.hasOwn(current.series, name)), unit])
    .filter(([title, columns]) =>
      columns.length && [title, ...columns].some(name => name.toLowerCase().includes(query)));
  const key = JSON.stringify([current.id, chartSize.value, visible, current.rows > 0]);
  if (key !== chartKey) {
    chartObserver?.disconnect();
    for (const card of cards.values()) if (card.plot.classList.contains("js-plotly-plot")) Plotly.purge(card.plot);
    cards.clear();
    plots.replaceChildren();
    chartKey = key;
    for (const definition of visible) {
      const section = document.createElement("section");
      section.className = "chart";
      const heading = document.createElement("h2");
      heading.textContent = definition[0];
      const latest = document.createElement("p");
      latest.className = "latest";
      const plot = document.createElement("div");
      plot.className = "plot";
      section.append(heading, latest, plot);
      plots.append(section);
      cards.set(section, {definition, latest, plot, visible: !chartObserver, revision: null});
      chartObserver?.observe(section);
    }
    if (!visible.length) {
      const message = document.createElement("p");
      message.textContent = !current.rows && !query ? "Waiting for complete CSV rows." :
        query ? "No charts match this filter." : "No columns for this view. Try All metrics.";
      plots.append(message);
    }
  }
  for (const card of cards.values()) drawCard(card);
  showStatus();
}

function showStatus() {
  if (!current) return;
  const {name, rows, step} = current;
  statusLine.textContent = name + " ┬╖ " + rows + " updates ┬╖ " + cards.size + " charts" +
    (step.length < rows ? " ┬╖ showing last " + step.length : "") +
    (paused ? " ┬╖ paused" : " ┬╖ checks every 3 seconds");
}

async function refresh(force = false) {
  if (refreshing) {
    refreshPending ||= force;
    return;
  }
  if (paused && !force) return;
  refreshing = true;
  try {
    const listResponse = await fetch("/api/runs", {cache: "no-store"});
    if (!listResponse.ok) throw new Error(await listResponse.text());
    const nextRuns = await listResponse.json();
    if (JSON.stringify(runs) !== JSON.stringify(nextRuns)) {
      runs = nextRuns;
      refreshOptions(run, runs.map(item => [item.id, item.name]), run.value);
    }
    if (!run.value) {
      statusLine.textContent = "No runs found. Use --build-dir if your builds are outside the repository.";
      return;
    }
    const selected = run.value;
    const known = current?.id === selected ? "&known=" + encodeURIComponent(current.revision) : "";
    const response = await fetch("/api/run?id=" + encodeURIComponent(selected) + known, {cache: "no-store"});
    if (response.status === 204) {
      showStatus();
      return;
    }
    if (!response.ok) throw new Error(await response.text());
    const data = await response.json();
    if (selected !== run.value) return;
    if (current?.id !== data.id) leaguePage = 0;
    current = data;
    render();
  } catch (error) {
    statusLine.textContent = "Could not read the latest data. " + error.message;
  } finally {
    refreshing = false;
    if (refreshPending) {
      refreshPending = false;
      refresh(true);
    }
  }
}
run.addEventListener("change", () => refresh(true));
view.addEventListener("change", render);
metric.addEventListener("change", render);
metricSearch.addEventListener("input", render);
chartSize.addEventListener("change", render);
pause.addEventListener("click", () => {
  paused = !paused;
  pause.textContent = paused ? "Resume refresh" : "Pause refresh";
  refresh(true);
});
refresh();
setInterval(refresh, 3000);
</script>
</body>
</html>
""".encode()


def numeric(text):
    try:
        value = float(text)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


class Logs:
    def __init__(self, build_dir, explicit_files, max_points):
        self.build_dir = build_dir
        self.explicit_files = explicit_files
        self.max_points = max_points
        self.train_dirs = []
        self.next_directory_scan = 0.0

    def catalog(self):
        if self.explicit_files:
            candidates = self.explicit_files
        else:
            now = monotonic()
            if now >= self.next_directory_scan:
                directories = [path for path in self.build_dir.glob("**/train") if path.is_dir()]
                if self.build_dir.name.lower() == "train":
                    directories.append(self.build_dir)
                # Reuse known train roots between checks. New runs within them appear immediately.
                self.train_dirs = directories
                self.next_directory_scan = now + 30
            candidates = [path for root in self.train_dirs for filename in ("training.csv", "stats.csv")
                          for path in root.glob(f"*/{filename}")]
        by_path = {}
        for path in candidates:
            try:
                by_path[path.resolve()] = path.stat().st_mtime_ns
            except OSError:
                continue
        paths = sorted(by_path, key=by_path.get, reverse=True)
        return {hashlib.sha256(str(path).encode()).hexdigest()[:16]: path for path in paths}

    def label(self, path):
        for root in (self.build_dir.resolve(), REPO_ROOT):
            try:
                return path.relative_to(root).as_posix()
            except ValueError:
                continue
        return path.as_posix()

    @staticmethod
    def model_file(path, name):
        return path.parent / "models" / name

    def revision(self, path):
        signatures = []
        for source in (path, *(self.model_file(path, name) for name in MODEL_CSVS)):
            try:
                stat = source.stat()
                signatures.append(f"{stat.st_mtime_ns}:{stat.st_size}")
            except FileNotFoundError:
                signatures.append("-")
        return "/".join(signatures)

    @lru_cache(maxsize=8)
    def model_tables(self, path, revision):
        tables = {}
        for name in MODEL_CSVS:
            try:
                with self.model_file(path, name).open(encoding="utf-8-sig", newline="") as stream:
                    reader = csv.DictReader(stream)
                    tables[name] = [row for row in reader if None not in row and None not in row.values()]
            except FileNotFoundError:
                tables[name] = []
        return tables

    @lru_cache(maxsize=8)
    def read(self, path, revision):
        with path.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.reader(line for line in stream if line.endswith(("\n", "\r")))
            headers = next(reader, [])
            if not headers:
                return [], {}, 0, "Training update"
            x_name = next((name for name in ("Policy step", "Update", "Step") if name in headers), None)
            x_index = headers.index(x_name) if x_name else None
            tables = self.model_tables(path, revision)
            ratings = {row["Model"]: numeric(row["Elo"]) for row in tables["ratings.csv"]
                       if "Model" in row and "Elo" in row}
            match_scores = {}
            for match in tables["matches.csv"]:
                for flag in ("Previous", "Leader"):
                    if match.get(flag) != "1":
                        continue
                    w, d, l = (numeric(match.get(field, "")) for field in ("Wins", "Draws", "Losses"))
                    if None in (w, d, l) or w + d + l <= 0:
                        continue
                    score = match_scores.setdefault((match.get("Model"), flag), [0, 0])
                    score[0] += w + .5 * d
                    score[1] += w + d + l
            recent_ratings = deque(maxlen=5)
            best_rating = -math.inf
            derived = ["League refitted", "League trend (5)", "League best so far",
                       "League trial score", "Score vs previous", "Score vs leader", "Average bots reward"]
            model_index = headers.index("League model") if "League model" in headers else None
            tail = deque(maxlen=self.max_points or None)
            seen_data = set()
            text_columns = set()
            count = 0
            for values in reader:
                if len(values) != len(headers):
                    continue
                count += 1
                row = dict(zip(headers, map(numeric, values)))
                text_columns.update(name for name, value in zip(headers, values)
                                    if row[name] is None and value.strip().lower() not in ("", "nan", "inf", "-inf", "+inf"))
                step = row.get(x_name) if x_index is not None else count
                if step is None:
                    step = count
                model = values[model_index] if model_index is not None else ""
                fitted = ratings.get(model)
                if fitted is not None:
                    recent_ratings.append(fitted)
                    best_rating = max(best_rating, fitted)
                    row["League refitted"] = fitted
                    row["League best so far"] = best_rating
                    if len(recent_ratings) == recent_ratings.maxlen:
                        row["League trend (5)"] = sum(recent_ratings) / len(recent_ratings)
                w, d, l = (row.get("League " + result) for result in ("wins", "draws", "losses"))
                if None not in (w, d, l) and w + d + l > 0:
                    row["League trial score"] = (w + .5 * d) / (w + d + l)
                for flag, field in (("Previous", "Score vs previous"), ("Leader", "Score vs leader")):
                    tally = match_scores.get((model, flag))
                    if tally:
                        row[field] = tally[0] / tally[1]
                if row.get("Average first bot reward") is not None and row.get("Average second bot reward") is not None:
                    row["Average bots reward"] = (row["Average first bot reward"] + row["Average second bot reward"]) / 2
                seen_data.update(name for name, value in row.items() if value is not None and name != x_name)
                tail.append((step, row))
            columns = [name for name in dict.fromkeys(headers + derived)
                       if name != x_name and (name in seen_data or (name in headers and name not in text_columns))]
            return [x for x, _ in tail], {name: [row.get(name) for _, row in tail] for name in columns}, count, x_name or "Training update"


def create_server(logs, port):
    plotly_js = get_plotlyjs().encode()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            request = urlsplit(self.path)
            if request.path == "/":
                self.send_payload(PAGE, "text/html; charset=utf-8")
            elif request.path == "/plotly.js":
                self.send_payload(plotly_js, "application/javascript; charset=utf-8", "max-age=86400")
            elif request.path == "/api/runs":
                self.send_json([{"id": run_id, "name": logs.label(path)} for run_id, path in logs.catalog().items()])
            elif request.path == "/api/run":
                query = parse_qs(request.query)
                run_id = query.get("id", [""])[0]
                path = logs.catalog().get(run_id)
                if path is None:
                    self.send_error(404, "Run not found")
                    return
                try:
                    revision = logs.revision(path)
                    if query.get("known", [""])[0] == revision:
                        self.send_response(204)
                        self.send_header("Cache-Control", "no-store")
                        self.end_headers()
                        return
                    step, series, count, label = logs.read(path, revision)
                    model_tables = logs.model_tables(path, revision)
                except (OSError, UnicodeError, csv.Error):
                    self.send_error(503, "CSV temporarily unavailable")
                    return
                self.send_json({"id": run_id, "name": logs.label(path), "kind": path.name, "revision": revision,
                                "step": step, "series": series, "rows": count, "x_label": label,
                                "model_tables": model_tables})
            else:
                self.send_error(404)

        def send_json(self, data):
            self.send_payload(json.dumps(data, separators=(",", ":"), allow_nan=False).encode(), "application/json")

        def send_payload(self, data, content_type, cache="no-store"):
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", cache)
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, format_string, *args):
            pass

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, nargs="*", help="CSV runs to include, or auto-discover if omitted")
    parser.add_argument("--build-dir", type=Path, default=DEFAULT_BUILD, help="DDNet build folder to scan")
    parser.add_argument("--port", type=int, default=0, help="Local port (default: choose a free port)")
    parser.add_argument("--max-points", type=int, default=0, help="Recent updates to plot (default: all)")
    parser.add_argument("--no-browser", action="store_true", help="Print the URL without opening the browser")
    args = parser.parse_args()
    if args.max_points < 0:
        parser.error("--max-points must be zero or positive")
    for path in args.csv:
        if not path.is_file():
            parser.error(f"Cannot find {path}")
    with create_server(Logs(args.build_dir, args.csv, args.max_points), args.port) as server:
        url = f"http://127.0.0.1:{server.server_port}/"
        print(f"DDNet Volleyball Training: {url} (Ctrl+C to stop)", flush=True)
        if not args.no_browser:
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
