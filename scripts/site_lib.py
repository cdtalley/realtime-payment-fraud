"""Static-site helpers for the demo pages. Standard library only.

Used by scripts/build_site.py in each showcase repo. Every number on a page
comes from the repo's committed output (docs/*.json); nothing is typed in by hand
unless it is copied from the README, and then it is cross-checked in build_site.py.
"""
from __future__ import annotations

import html
import shutil
from pathlib import Path

PORTFOLIO = "https://www.draketalley.ai"
AUTHOR = "Drake Talley"
esc = html.escape

CSS = """
:root{--bg:#05070c;--card:#0a0f1a;--border:#1a2236;--fg:#e9eef8;--muted:#98a3ba;--accent:#6d9bff;--accent-d:#1548cf;--bad:#e0707a;--ok:#6cc59a;--warn:#d9a24b}
*{box-sizing:border-box}html{-webkit-text-size-adjust:100%}
body{margin:0;background:var(--bg);color:var(--fg);font:16px/1.6 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Helvetica,Arial,sans-serif}
a{color:var(--accent)}a:hover{color:#fff}
code,pre,.mono{font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace}
.wrap{max-width:980px;margin:0 auto;padding:0 20px}
nav{border-bottom:1px solid var(--border)}
nav .wrap{display:flex;gap:20px;align-items:center;justify-content:space-between;height:56px;font-size:14px}
nav .l{display:flex;gap:18px;flex-wrap:wrap}
nav a{color:var(--muted);text-decoration:none}nav a:hover{color:var(--fg)}
nav .brand{color:var(--fg);font-weight:600}
header.hero{padding:56px 0 36px}
.kicker{font:13px ui-monospace,Menlo,monospace;color:var(--accent);letter-spacing:.02em}
h1{font-size:clamp(30px,5.4vw,46px);line-height:1.12;margin:10px 0 16px;letter-spacing:-.02em;font-weight:650}
.lede{font-size:18px;color:#c9d2e4;max-width:760px;margin:0 0 22px}
.btns{display:flex;gap:12px;flex-wrap:wrap}
.btn{display:inline-block;padding:9px 16px;border:1px solid var(--border);border-radius:8px;text-decoration:none;color:var(--fg);font-size:14px;background:var(--card)}
.btn.p{background:var(--accent-d);border-color:var(--accent-d)}.btn:hover{border-color:var(--accent);color:#fff}
section{padding:34px 0;border-top:1px solid var(--border)}
h2{font-size:24px;margin:0 0 6px;letter-spacing:-.01em;font-weight:650}
h3{font-size:17px;margin:26px 0 8px;font-weight:600}
p{margin:10px 0}.sub{color:var(--muted);margin:0 0 18px;max-width:760px}
.pill{display:inline-block;font:12px ui-monospace,Menlo,monospace;padding:2px 9px;border:1px solid #2a3552;border-radius:999px;color:var(--warn);vertical-align:middle;margin-left:8px;white-space:nowrap}
.grid{display:grid;gap:14px;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));margin:18px 0}
.stat{background:var(--card);border:1px solid var(--border);border-radius:10px;padding:16px}
.stat .v{font-size:30px;font-weight:650;letter-spacing:-.02em;line-height:1.1}
.stat .k{color:var(--muted);font-size:13px;margin-top:6px}
.card{background:var(--card);border:1px solid var(--border);border-radius:10px;padding:18px;margin:16px 0}
.card h3{margin-top:0}
.tbl{margin:16px 0;border:1px solid var(--border);border-radius:10px;overflow:hidden}
.tbl-hint{display:none;font:11px ui-monospace,Menlo,monospace;color:var(--muted);padding:6px 12px;border-bottom:1px solid var(--border);letter-spacing:.02em}
.tbl-fade{position:relative}
.tbl-scroll{overflow-x:auto;-webkit-overflow-scrolling:touch}
.tbl-fade::after{content:"";position:absolute;top:0;right:0;bottom:0;width:28px;pointer-events:none;background:linear-gradient(90deg,transparent,var(--bg));opacity:0}
table{border-collapse:collapse;width:100%;font-size:14px;min-width:520px}
th,td{padding:9px 12px;text-align:left;border-bottom:1px solid var(--border);vertical-align:top}
th{background:var(--card);color:var(--muted);font-weight:600;font-size:12px;text-transform:uppercase;letter-spacing:.04em}
tr:last-child td{border-bottom:0}td.n,th.n{text-align:right;font-variant-numeric:tabular-nums}
pre{background:var(--card);border:1px solid var(--border);border-radius:10px;padding:14px 16px;overflow-x:auto;font-size:13px;line-height:1.55;margin:14px 0}
code{font-size:.92em;background:#0d1424;padding:1px 5px;border-radius:4px}pre code{background:none;padding:0}
figure{margin:18px 0}figcaption{color:var(--muted);font-size:13px;margin-top:8px}
svg{display:block;max-width:100%;height:auto}
.fig{background:var(--card);border:1px solid var(--border);border-radius:10px;padding:14px;overflow:hidden}
.fig img{display:block;width:100%;height:auto;border-radius:6px;background:transparent;filter:invert(1) hue-rotate(180deg) brightness(1.04) contrast(1.04)}
.bars{margin:14px 0 4px}.br{display:grid;grid-template-columns:minmax(120px,240px) 1fr 76px;gap:12px;align-items:center;margin:9px 0}
.bl{font:13.5px ui-monospace,Menlo,monospace;color:#c9d2e4}.bt{background:#0f1730;border-radius:5px;height:20px;overflow:hidden}.bf{height:100%;border-radius:5px}.bv{font:14px ui-monospace,Menlo,monospace;text-align:right}
th,td{min-width:64px}
.desk{display:block}.mob{display:none}
.two{display:grid;gap:18px;grid-template-columns:1fr 1fr}
ul.tight{padding-left:20px;margin:8px 0}ul.tight li{margin:5px 0}
footer{border-top:1px solid var(--border);padding:28px 0 44px;color:var(--muted);font-size:14px}
@media(max-width:700px){
.grid{grid-template-columns:repeat(2,1fr);gap:10px}.stat{padding:12px}.stat .v{font-size:22px}
.br{grid-template-columns:1fr 70px;gap:4px 10px}.bl{grid-column:1/-1}
.desk{display:none}.mob{display:block}.two{grid-template-columns:1fr}
header.hero{padding:36px 0 24px}nav .brand{display:none}h2{font-size:21px}
.tbl-hint{display:block}.tbl-fade::after{opacity:1}
}
"""


def pill(text="Synthetic data"):
    return f'<span class="pill">{esc(text)}</span>'


def stat(value, label):
    return f'<div class="stat"><div class="v">{esc(str(value))}</div><div class="k">{label}</div></div>'


def stats(items):
    return '<div class="grid">' + "".join(stat(v, k) for v, k in items) + "</div>"


def table(headers, rows, numeric=()):
    th = "".join(f'<th class="{"n" if i in numeric else ""}">{h}</th>' for i, h in enumerate(headers))
    body = ""
    for r in rows:
        body += "<tr>" + "".join(
            f'<td class="{"n" if i in numeric else ""}">{c}</td>' for i, c in enumerate(r)
        ) + "</tr>"
    return (
        '<div class="tbl"><div class="tbl-hint">swipe to see more</div>'
        f'<div class="tbl-fade"><div class="tbl-scroll"><table><thead><tr>{th}</tr></thead><tbody>{body}</tbody></table></div></div></div>'
    )


def code(text):
    return f"<pre><code>{esc(text)}</code></pre>"


def fig_img(src, alt, caption=""):
    cap = f"<figcaption>{caption}</figcaption>" if caption else ""
    return f'<figure><div class="fig"><img src="{esc(src)}" alt="{esc(alt)}"></div>{cap}</figure>'


def hbar(items, vmax=None, title="", unit="", fmt="{:g}", label_w=None, width=None):
    """items: list of (label, value, color or None). Responsive HTML/CSS bars sized from the real values."""
    vmax = vmax or max(v for _, v, *_ in items) or 1
    rows = []
    for it in items:
        label, v = it[0], it[1]
        color = it[2] if len(it) > 2 and it[2] else "#6d9bff"
        pct = max(0.5, 100.0 * v / vmax)
        rows.append(
            f'<div class="br"><div class="bl">{esc(label)}</div>'
            f'<div class="bt"><div class="bf" style="width:{pct:.2f}%;background:{color}"></div></div>'
            f'<div class="bv">{esc(fmt.format(v))}{esc(unit)}</div></div>'
        )
    return f'<div class="bars" role="img" aria-label="{esc(title)}">' + "".join(rows) + "</div>"


def chart_card(title, svg, caption=""):
    cap = f'<p class="sub" style="margin:10px 0 0">{caption}</p>' if caption else ""
    return f'<div class="card"><h3>{title}</h3>{svg}{cap}</div>'


def flow(nodes, edges, cols=3, node_w=210, node_h=70, gx=56, gy=46, mobile_order=None):
    """nodes: {id: (label, sub, col, row)}; edges: [(a, b, label|None)].
    Returns two SVGs: a grid layout for wide screens and a vertical list for narrow ones."""
    def pos(c, r):
        return 12 + c * (node_w + gx), 12 + r * (node_h + gy)
    rows = max(n[3] for n in nodes.values()) + 1
    W = 24 + cols * node_w + (cols - 1) * gx
    H = 24 + rows * node_h + (rows - 1) * gy
    defs = '<defs><marker id="ah%s" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0L10 5L0 10z" fill="#6d9bff"/></marker></defs>'

    def node_svg(x, y, label, sub, w=node_w, h=node_h):
        t = (
            f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="9" fill="#0a0f1a" stroke="#2a3552"/>'
            f'<text x="{x + w / 2}" y="{y + (28 if sub else h / 2 + 5)}" text-anchor="middle" fill="#e9eef8" font-size="15" font-weight="600" font-family="-apple-system,Segoe UI,Roboto,sans-serif">{esc(label)}</text>'
        )
        if sub:
            t += f'<text x="{x + w / 2}" y="{y + 50}" text-anchor="middle" fill="#98a3ba" font-size="12.5" font-family="-apple-system,Segoe UI,Roboto,sans-serif">{esc(sub)}</text>'
        return t

    def build(uid):
        parts = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="Architecture diagram" xmlns="http://www.w3.org/2000/svg">', defs % uid]
        for a, b, lab in edges:
            na, nb = nodes[a], nodes[b]
            ax, ay = pos(na[2], na[3])
            bx, by = pos(nb[2], nb[3])
            if na[3] == nb[3]:
                if nb[2] > na[2]:
                    x1, x2 = ax + node_w, bx
                else:
                    x1, x2 = ax, bx + node_w
                y1 = y2 = ay + node_h / 2
                d = f"M{x1} {y1}L{x2 + (-3 if x2 > x1 else 3)} {y2}"
                lx, ly = (x1 + x2) / 2, y1 - 8
            elif na[2] == nb[2]:
                x1 = x2 = ax + node_w / 2
                if nb[3] > na[3]:
                    y1, y2 = ay + node_h, by
                else:
                    y1, y2 = ay, by + node_h
                d = f"M{x1} {y1}L{x2} {y2 + (-3 if y2 > y1 else 3)}"
                lx, ly = x1 + 8, (y1 + y2) / 2 + 4
            else:
                x1, y1 = ax + node_w / 2, ay + node_h
                x2, y2 = bx + node_w / 2, by
                if nb[3] < na[3]:
                    y1, y2 = ay, by + node_h
                ym = (y1 + y2) / 2
                d = f"M{x1} {y1}L{x1} {ym}L{x2} {ym}L{x2} {y2 + (-3 if y2 > y1 else 3)}"
                lx, ly = (x1 + x2) / 2, ym - 6
            parts.append(f'<path d="{d}" fill="none" stroke="#6d9bff" stroke-width="1.6" marker-end="url(#ah{uid})"/>')
            if lab:
                parts.append(f'<text x="{lx}" y="{ly}" text-anchor="middle" fill="#98a3ba" font-size="12" font-family="-apple-system,Segoe UI,Roboto,sans-serif">{esc(lab)}</text>')
        for nid, (label, sub, c, r) in nodes.items():
            x, y = pos(c, r)
            parts.append(node_svg(x, y, label, sub))
        parts.append("</svg>")
        return "".join(parts)

    order = mobile_order or sorted(nodes, key=lambda k: (nodes[k][3], nodes[k][2]))
    mw, mh, mg = 330, 62, 30
    MH = 24 + len(order) * mh + (len(order) - 1) * mg
    mp = [f'<svg viewBox="0 0 {mw + 24} {MH}" role="img" aria-label="Architecture diagram (stacked)" xmlns="http://www.w3.org/2000/svg">', defs % "m"]
    for i, nid in enumerate(order):
        y = 12 + i * (mh + mg)
        label, sub = nodes[nid][0], nodes[nid][1]
        if i:
            mp.append(f'<path d="M{12 + mw / 2} {y - mg}L{12 + mw / 2} {y - 3}" stroke="#6d9bff" stroke-width="1.6" marker-end="url(#ahm)"/>')
        mp.append(node_svg(12, y, label, sub, mw, mh).replace('y="%s"' % (y + 28), 'y="%s"' % (y + 25)).replace('y="%s"' % (y + 50), 'y="%s"' % (y + 45)))
    mp.append("</svg>")
    return f'<div class="fig"><div class="desk">{build("d")}</div><div class="mob">{"".join(mp)}</div></div>'


OG_BASE = "https://realtime-payment-fraud.vercel.app"


def page(*, repo, title, tagline, lede, sections, desc, kicker=None, extra_links=()):
    gh = f"https://github.com/cdtalley/{repo}"
    links = "".join(f'<a class="btn" href="{esc(u)}">{esc(t)}</a>' for t, u in extra_links)
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{esc(title)} | {AUTHOR}</title>
<meta name="description" content="{esc(desc)}">
<meta name="theme-color" content="#05070c">
<meta property="og:title" content="{esc(title)}"><meta property="og:description" content="{esc(desc)}">
<meta property="og:type" content="website"><meta property="og:url" content="{OG_BASE}/">
<meta property="og:image" content="{OG_BASE}/og.png"><meta property="og:image:width" content="1200"><meta property="og:image:height" content="630">
<meta name="twitter:card" content="summary_large_image"><meta name="twitter:title" content="{esc(title)}"><meta name="twitter:description" content="{esc(desc)}"><meta name="twitter:image" content="{OG_BASE}/og.png">
<link rel="canonical" href="{OG_BASE}/">
<link rel="icon" href="favicon.svg" type="image/svg+xml">
<link rel="icon" href="favicon.ico" sizes="any">
<style>{CSS}</style></head>
<body>
<nav><div class="wrap"><a class="brand" href="{PORTFOLIO}">{AUTHOR}</a>
<div class="l"><a href="#results">Results</a><a href="#run">Run it</a><a href="{gh}">GitHub</a><a href="{PORTFOLIO}">draketalley.ai</a></div></div></nav>
<header class="hero"><div class="wrap">
<div class="kicker">{esc(kicker or repo)}</div>
<h1>{esc(tagline)}</h1>
<p class="lede">{lede}</p>
<div class="btns"><a class="btn p" href="{gh}">View source on GitHub</a><a class="btn" href="{PORTFOLIO}">More work: draketalley.ai</a>{links}</div>
</div></header>
<main><div class="wrap">
{sections}
</div></main>
<footer><div class="wrap">Built by {AUTHOR}. Every result on this page comes from running the code in
<a href="{gh}">{repo}</a> on <strong>synthetic data</strong>; no client data is involved.
&middot; <a href="{PORTFOLIO}">draketalley.ai</a></div></footer>
</body></html>"""


def section(id_, heading, body, sub="", synthetic=False):
    p = pill() if synthetic else ""
    s = f'<p class="sub">{sub}</p>' if sub else ""
    return f'<section id="{id_}"><h2>{heading}{p}</h2>{s}{body}</section>'


def write_site(out: Path, html_text: str, copy=(), root: Path | None = None):
    out.mkdir(parents=True, exist_ok=True)
    og = Path(__file__).resolve().parent.parent / "docs" / "og.png"
    if og.exists():
        shutil.copy(og, out / "og.png")
    (out / "index.html").write_text(html_text, encoding="utf-8")
    (out / "img").mkdir(exist_ok=True)
    for src in copy:
        shutil.copy(src, out / "img" / Path(src).name)
    # Favicon: prefer docs/ next to the calling build script's repo root.
    base = root
    if base is None and copy:
        # docs/*.png -> docs/
        base = Path(copy[0]).resolve().parent
    if base is not None:
        for name in ("favicon.ico", "favicon.svg"):
            src = base / name
            if src.exists():
                shutil.copy(src, out / name)
