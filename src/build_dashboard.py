"""Build dashboard/index.html: a standalone copy of the dashboard that opens in any browser.

dashboard/dashboard_page.html is the dashboard's page code (as used in the Claude dashboard).
This script embeds the JSON files from dashboard/data and adds a small stand-in for the
`dash` helper (data, calc, draw, colors), so the same page runs offline with no server.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DASH = ROOT / "dashboard"

data = {p.stem: json.loads(p.read_text())["rows"] for p in sorted((DASH / "data").glob("*.json"))}
page = (DASH / "dashboard_page.html").read_text()

shim = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Reddit user engagement dashboard</title>
<script src="https://cdnjs.cloudflare.com/ajax/libs/d3/7.9.0/d3.min.js"></script>
<style>
:root{color-scheme:light dark;--color-fg:light-dark(#1f1f1f,#ececec);--color-fg-muted:light-dark(#6b6b6b,#a3a3a3);--color-bg:light-dark(#fafaf8,#161616);
--color-panel:light-dark(#fff,#1f1f1f);--color-border-line:light-dark(#e4e4e0,#333);--color-ok:#2e8b57;--color-warn:#d08a00;--color-bad:#c0392b;
--font-anthropic-sans:system-ui,-apple-system,Segoe UI,sans-serif;--font-anthropic-serif:Georgia,serif;
--cds-font-size-caption:12.5px;--cds-font-size-body:15px;--cds-font-size-heading:17px;--cds-font-size-title:30px;--cds-font-weight-medium:600;
--cds-gap-xs:4px;--cds-gap-sm:8px;--cds-gap-md:14px;--cds-gap-lg:22px;--cds-pad-lg:18px;--cds-radius:10px;
--cds-chart-grid:light-dark(#ececea,#2c2c2c);--cds-chart-axis:light-dark(#c9c9c4,#555);--cds-chart-reference:light-dark(#999,#888);--cds-chart-muted:light-dark(#b9b9b4,#666);
--cds-chart-status-critical:#d1495b;--cds-text-secondary:light-dark(#6b6b6b,#a3a3a3);--cds-surface-popover:light-dark(#fff,#262626);--cds-border:light-dark(#ddd,#3a3a3a);--cds-shadow-popover:0 4px 14px rgba(0,0,0,.15)}
body{margin:0;background:var(--color-bg)}#dash-root{max-width:1240px;margin:0 auto;padding:24px 18px}
.dash-select{font:inherit;padding:8px 10px;border-radius:8px;border:1px solid var(--color-border-line);background-color:var(--color-panel);color:var(--color-fg);min-height:40px}
.dash-skeleton{opacity:.35}
</style>
<script>
window.dash = (() => {
  const DATA = __DATA__;
  const calcs = {}, draws = {};
  const api = {
    colors: ['#2f6fdf', '#17a589', '#e67e22', '#d4ac0d'],
    data: (id) => id in calcs ? {status: 'ok', data: calcs[id]()} : (id in DATA ? {status: 'ok', data: DATA[id]} : {status: 'missing', data: []}),
    calc: (id, spec) => { calcs[id] = () => spec.fn(...spec.inputs.map((i) => api.data(i).data)); },
    draw: (name, fn) => { if (fn) draws[name] = fn; const f = draws[name]; if (!f) return; document.querySelectorAll(`[data-draw="${name}"]`).forEach((el) => f(el)); },
    onData: (fn) => fn(), params: () => ({}), setParams: () => {}, resetParams: () => {}, setLink: () => {}, refresh: () => {},
    _all: () => Object.keys(draws).forEach((n) => api.draw(n)),
  };
  return api;
})();
</script>
</head><body><div id="dash-root">
"""
tail = """
</div>
<script>dash._all(); let t; addEventListener('resize', () => { clearTimeout(t); t = setTimeout(() => dash._all(), 150); });</script>
</body></html>
"""
# the page registers its drawings while loading; dash._all() then draws them once the DOM is in place
page = page.replace("dash.draw(name, (sel) =>", "dash.draw(name, (sel) =>")
out = shim.replace("__DATA__", json.dumps(data)) + page + tail
(DASH / "index.html").write_text(out)
print(f"wrote dashboard/index.html ({len(out) // 1024} KB)")
