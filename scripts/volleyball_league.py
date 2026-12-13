"""Run from the Release folder, or pass the path to one train/<run> directory."""
import argparse
import csv
import math
import statistics
import webbrowser
from collections import defaultdict
from datetime import datetime
from html import escape
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path


def rows(path):
    if path.is_file():
        with path.open(encoding="utf-8-sig", newline="") as stream:
            yield from csv.DictReader(stream)


def latest(folder):
    if (folder / "stats.csv").is_file():
        return folder
    root = folder / "train" if (folder / "train").is_dir() else folder
    return max((p.parent for p in root.glob("*/stats.csv")),
               key=lambda d: (d / "stats.csv").stat().st_mtime_ns, default=None)


def load(run):
    ratings = {r["Model"]: float(r["Elo"]) for r in rows(run / "models/ratings.csv")}
    matches = defaultdict(list)
    for m in rows(run / "models/matches.csv"):
        if int(m["Block"]) >= 0:
            matches[m["Model"]].append(m)
    points, last, legacy = [], None, []
    for r in rows(run / "stats.csv"):
        if not r.get("Policy step") or None in r.values():
            continue
        last = int(r["Policy step"])
        if r.get("Anchor Elo"):
            legacy.append((last, float(r["Anchor Elo"])))
        name = r.get("League model")
        if name and name in ratings and len(matches[name]) == 4:
            points.append((last, ratings[name], matches[name]))
    return points, last, legacy


def score(points, role):
    games = [m for _, _, group in points for m in group if m[role] == "1"]
    w, d, l = (sum(int(m[key]) for m in games) for key in ("Wins", "Draws", "Losses"))
    total = w + d + l
    return (100 * (w + d / 2) / total if total else None), f"{w} W   {d} D   {l} L"


def chart(series, percent=False):
    data = [(x, y) for _, _, line in series for x, y in line if y is not None]
    if not data:
        return '<div class="blank">Waiting for the first eligible matchup.</div>'
    x0, x1 = min(x for x, y in data), max(x for x, y in data)
    y0, y1 = min(y for x, y in data), max(y for x, y in data)
    if percent:
        y0, y1 = 0, 100
    else:
        pad = max(40, (y1 - y0) * .12)
        y0, y1 = 10 * math.floor((y0-pad)/10), 10 * math.ceil((y1+pad)/10)
    def X(x):
        return 530 if x0 == x1 else 67 + 906 * (x-x0)/(x1-x0)
    def Y(y):
        return 219 - 200 * (y-y0)/(y1-y0)
    out = ['<svg viewBox="0 0 1010 260" role="img">']
    for i in range(5):
        val = y0 + (y1-y0) * i / 4
        yy = Y(val)
        dash = ' stroke-dasharray="4 5"' if percent and i == 2 else ''
        color = "#7e92a7" if dash else "#e2e8ef"
        out.append(f'<path d="M67 {yy}H973" stroke="{color}"{dash}/><text x="54" y="{yy+5}" text-anchor="end">{val:.0f}{"%" if percent else ""}</text>')
    for x in sorted({round(x0 + (x1-x0)*i/6) for i in range(7)}):
        out.append(f'<text x="{X(x)}" y="247" text-anchor="middle">{x}</text>')
    for label, color, line in series:
        values = [(x,y) for x,y in line if y is not None]
        coords = " ".join(f"{X(x):.1f},{Y(y):.1f}" for x,y in values)
        dash = ' stroke-dasharray="7 5"' if label == "Best so far" else ""
        out.append(f'<polyline points="{coords}" fill="none" stroke="{color}" stroke-width="2.7" stroke-linejoin="round"{dash}/>')
        for x,y in values:
            radius = 3.2 if len(values) < 120 else 1.8
            out.append(f'<circle cx="{X(x):.1f}" cy="{Y(y):.1f}" r="{radius}" fill="{color}"><title>Step {x} · {label} {y:.1f}{"%" if percent else ""}</title></circle>')
    return "".join(out) + '</svg><div class="legend">' + "".join(
        f'<span><b style="color:{color}">●</b> {name}</span>' for name,color,_ in series) + '</div>'


def card(title, value, note):
    return f'<div class="card">{title}<strong>{value}</strong><small>{note}</small></div>'


def render(folder):
    run = latest(folder)
    if run is None:
        return '<section>Waiting for a run with stats.csv in ' + escape(str(folder)) + '</section>'
    points, last, legacy = load(run)
    out = [f'<header><div><small>DDNET &nbsp; / &nbsp; VOLLEYBALL</small><h1>League progress</h1></div><div>Run {escape(run.name)}<br>Policy step {last if last is not None else "—"} · {datetime.now():%H:%M:%S}</div></header>']
    if points:
        ratings = [(x,y) for x,y,_ in points]
        avg = [(x,statistics.mean(q[1] for q in ratings[i-4:i+1])) for i,(x,_) in enumerate(ratings) if i>=4]
        best, peak = [], -math.inf
        for x,y in ratings:
            peak = max(peak,y)
            best.append((x,peak))
        diff = avg[-1][1] - avg[-6][1] if len(avg) >= 6 else None
        out.append('<div class="cards">')
        out.append(card("Latest rating", f"{ratings[-1][1]:.0f}", f"Evaluated at step {ratings[-1][0]}"))
        out.append(card("Change in mean", f"{diff:+.1f}" if diff is not None else "—",
                        "Last 5 vs preceding 5" if diff is not None else "Needs 10 evaluations"))
        for role, name in (("Previous", "vs previous"), ("Leader", "vs leader")):
            value, wdl = score(points[-5:], role)
            out.append(card(name, f"{value:.1f}%" if value is not None else "—", wdl))
        out.append('</div><section><h2>Playing strength</h2><p>Each checkpoint uses the latest league fit. Earlier ratings can move as new results arrive. The horizontal axis shows PPO updates.</p>')
        out.append(chart([("Best so far","#c8891d",best), ("Checkpoint","#7399d3",ratings), ("5-checkpoint mean","#007f72",avg)]))
        out.append('</section><section><h2>Head-to-head score</h2><p>Last five evaluations at each step. A draw counts as half a win. Above 50% means more wins than losses. The previous checkpoint can also be the leader.</p>')
        out.append(chart([(name,color,[(x,score(points[max(0,i-4):i+1],role)[0]) for i,(x,_,_) in enumerate(points)])
                          for role,name,color in (("Previous","Previous checkpoint","#007f72"),("Leader","Leader at the time","#875fc1"))], True))
        out.append('</section><section><h2>Latest evaluation</h2><table><tr><th>Opponent</th><th>Wins</th><th>Draws</th><th>Losses</th></tr>')
        for m in points[-1][2]:
            name = escape(m["Opponent"])
            tags = " · ".join(t for t in ("Previous","Leader") if m[t]=="1")
            out.append(f'<tr><td>{name} {tags}</td><td>{int(m["Wins"])}</td><td>{int(m["Draws"])}</td><td>{int(m["Losses"])}</td></tr>')
        out.append('</table></section>')
    else:
        out.append('<section><h2>Waiting for a completed league evaluation</h2><p>New runs start at update 100. Resumed runs evaluate at multiples of 10. Training rewards alone cannot establish a league rating.</p></section>')
    if legacy:
        out.append('<section><h2>Earlier anchor ratings</h2><p>Fixed-opponent scores use a separate scale.</p>' + chart([("Anchor Elo","#7093c7",legacy)]) + '</section>')
    return "".join(out)


STYLE = """<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Volleyball league</title><style>
*{box-sizing:border-box}body{margin:0 auto;padding:30px 22px 50px;max-width:1080px;background:#f2f5f8;color:#182e45;font:15px/1.5 system-ui,sans-serif;font-variant-numeric:tabular-nums}
header,.cards,.legend{display:flex;justify-content:space-between;align-items:center;gap:14px}header{margin-bottom:20px}header div:last-child{text-align:right;color:#51657c}
h1,h2,p{margin:0}h1{font-size:30px;letter-spacing:-1px}h2{font-size:20px}p,small{color:#566980}header small{color:#007f72;letter-spacing:1px;font-weight:700}
.card,section{background:white;border:1px solid #dfe6ee;border-radius:14px;padding:18px 22px}.card{flex:1;align-self:stretch}.card strong{display:block;font-size:30px}section{margin-top:16px}
svg{display:block;width:100%;margin-top:12px}text{fill:#4c627c;font-size:14px}circle:hover{r:6px}.legend{justify-content:center;flex-wrap:wrap;font-size:14px;gap:25px}table{width:100%;border-collapse:collapse;text-align:right}td,th{padding:9px;border-bottom:1px solid #e6ecf2}td:first-child,th:first-child{text-align:left;overflow-wrap:anywhere}.blank{padding:40px 0;color:#52637c}
@media(max-width:750px){.cards{display:grid;grid-template-columns:1fr 1fr}.card,section{padding:12px}body{font-size:13px;padding:12px}h1{font-size:23px}td,th{padding:4px}text{font-size:19px}}
</style><body>"""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", nargs="?", type=Path, default=Path.cwd())
    parser.add_argument("--export", type=Path, help="Save a static HTML snapshot and exit")
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    if args.export:
        args.export.write_text(STYLE + render(args.folder) + "</body></html>", encoding="utf-8")
        return

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path != "/":
                self.send_error(404)
                return
            try:
                content = render(args.folder)
            except (OSError, ValueError, KeyError, csv.Error):
                content = "<section>Could not read the run. Retrying in ten seconds.</section>"
            page = STYLE + '<main>' + content + """</main><script>
setInterval(async()=>{try{const r=await fetch('/',{cache:'no-store'});if(r.ok){
const next=new DOMParser().parseFromString(await r.text(),'text/html');
document.querySelector('main').replaceWith(next.querySelector('main'))}}catch{}},10000)
</script></body></html>"""
            data = page.encode()
            self.send_response(200)
            self.send_header("Content-Type","text/html; charset=utf-8")
            self.send_header("Cache-Control","no-store")
            self.send_header("Content-Length",str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):
            pass

    with HTTPServer(("127.0.0.1",0), Handler) as server:
        url = f"http://127.0.0.1:{server.server_port}/"
        print(url, flush=True)
        if not args.no_browser:
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
