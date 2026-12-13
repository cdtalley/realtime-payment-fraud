"""Build the static demo page for realtime-payment-fraud into site/.

Reads the committed output of `make benchmark` (docs/results.json and the two charts in docs/).
Standard library only, so it runs in a plain Vercel build container with no install step.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from site_lib import (chart_card, code, fig_img, flow, hbar, page, section, stats, table, write_site)  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
R = json.loads((ROOT / "docs/results.json").read_text())
assert R["data"]["synthetic"] is True
D, T, LAT, DOL = R["data"], R["test_metrics"], R["latency"], R["dollars"]
M, RB, MR = DOL["model_cost_tuned"], DOL["rules_baseline"], DOL["model_at_rules_fpr"]
usd = lambda v: f"${v:,.0f}"  # noqa: E731

hero = stats(
    [
        (f'{M["recall"]:.0%} / {M["false_positive_rate"]:.2%}', "fraud caught / good customers declined, cost-tuned model"),
        (usd(DOL["model_extra_net_savings_vs_rules_usd"]), "more net savings than a 4-rule baseline over the 15-day test window"),
        (f'{LAT["server_ms"]["p50"]:.2f} ms', f'p50 scoring time inside the service (p99 {LAT["server_ms"]["p99"]:.2f} ms)'),
        (f'{LAT["online_offline_feature_mismatches"]}', f'online vs offline feature mismatches over {LAT["requests"]:,} replayed requests'),
    ]
)

arch = flow(
    nodes={
        "req": ("POST /score", "one authorization request", 0, 0),
        "fe": ("FeatureEngine.compute", "velocity, merchant, graph", 1, 0),
        "model": ("LightGBM", "single-thread predict", 2, 0),
        "dec": ("Decision", "score vs cost-tuned threshold", 2, 1),
        "upd": ("FeatureEngine.update", "fold the transaction into state", 1, 1),
        "store": ("Online store", "in-memory or Redis", 0, 1),
        "hist": ("Historical stream", "replayed through the same engine", 0, 2),
        "train": ("Time split + maturity gap", "labels as known on the training date", 1, 2),
        "tune": ("Threshold in dollars", "missed fraud + friction cost", 2, 2),
    },
    edges=[("req", "fe", None), ("fe", "model", None), ("model", "dec", None), ("fe", "upd", None), ("upd", "store", None), ("hist", "train", None), ("train", "tune", None)],
    mobile_order=["req", "fe", "model", "dec", "upd", "store", "hist", "train", "tune"],
)

net_svg = hbar(
    [("rules baseline", RB["net_savings_usd"], "#e0707a"), ("model, cost-tuned", M["net_savings_usd"], "#6d9bff"), ("model at rules' decline rate", MR["net_savings_usd"], "#8fb3ff")],
    vmax=250000, title="Net savings on the test window", fmt="${:,.0f}", label_w=230,
)
fd_svg = hbar(
    [("rules baseline", RB["false_declines"], "#e0707a"), ("model, cost-tuned", M["false_declines"], "#6d9bff")],
    vmax=RB["false_declines"], title="Good customers declined", fmt="{:,.0f}", label_w=190,
)


def prow(name, d, bold=False):
    b = (lambda s: f"<strong>{s}</strong>") if bold else (lambda s: s)
    return [b(name), b(f'{d["recall"]:.1%}'), b(f'{d["false_declines"]:,} ({d["false_positive_rate"]:.2%})'), usd(d["fraud_loss_prevented_usd"]), usd(d["friction_cost_usd"]), b(usd(d["net_savings_usd"]))]


dol_tbl = table(
    ["Policy", "Fraud caught", "Good customers declined", "Fraud loss prevented", "Friction cost", "Net savings"],
    [prow("Rules baseline (4 rules)", RB), prow("Model, cost-tuned threshold", M, True), prow("Model at the rules' decline rate", MR)],
    numeric=(1, 2, 3, 4, 5),
)
rank_tbl = table(
    ["Metric (test window, days 45-60)", "Value"],
    [
        ["PR-AUC", f'<strong>{T["pr_auc"]:.3f}</strong> (base rate {T["base_rate"]:.3f})'],
        ["ROC-AUC", f'{T["roc_auc"]:.3f}'],
        ["Recall at 1% false-positive rate", f'<strong>{T["recall_at_1%_fpr"]:.1%}</strong>'],
        ["Recall at 0.1% false-positive rate", f'{T["recall_at_0.1%_fpr"]:.1%}'],
    ],
    numeric=(1,),
)
ab = R["label_delay_ablation"]
lat_tbl = table(
    ["", "p50", "p95", "p99"],
    [
        ["Scoring inside the service (features + model + decision)", f'<strong>{LAT["server_ms"]["p50"]:.2f} ms</strong>', f'{LAT["server_ms"]["p95"]:.2f} ms', f'{LAT["server_ms"]["p99"]:.2f} ms'],
        ["Client round trip over HTTP", f'{LAT["round_trip_ms"]["p50"]:.1f} ms', f'{LAT["round_trip_ms"]["p95"]:.1f} ms', f'{LAT["round_trip_ms"]["p99"]:.1f} ms'],
    ],
    numeric=(1, 2, 3),
)

body = ""
body += section("plain", "In plain language", "<p>Every card payment needs an instant approve-or-decline decision. Decline too little and the company pays for fraud, decline too much and it loses good customers. This project scores each payment in under a millisecond and sets the decline cutoff by dollar cost instead of a generic accuracy score. On 154,644 synthetic transactions it caught 92% of fraud while declining 0.64% of good customers, and saved $101,037 more than a hand-written rules baseline over a 15-day test window. All of the data is synthetic.</p>")
body += section(
    "what",
    "What it does",
    "<p>Every card-not-present payment gets one synchronous decision: approve or decline. Approve a stolen card and the business eats the goods, the refund and a chargeback fee. Decline a real customer and it loses the order, pays for the support call and often loses the customer. "
    "This repo is a runnable scoring system for that decision: a streaming feature pipeline with an online store, graph features that expose fraud rings, a LightGBM model trained the way chargeback labels actually arrive, and a decline threshold priced in dollars.</p>"
    "<p>Three design rules carry the results. One feature code path: training features come from replaying history through the same engine the API calls per request. Compute, then update: a transaction can never see itself. "
    "Labels arrive late: the training split leaves a maturity gap so the model never trains on labels that would not yet have existed.</p>",
)
body += section("arch", "Architecture", arch, "The offline path replays history through the same FeatureEngine the online path uses, so there is no second implementation to drift.")
body += section(
    "results",
    "Results",
    hero
    + f'<p>{D["transactions"]:,} synthetic transactions over {D["days"]} days from 6,000 customers, {D["fraud_rate"]:.1%} fraud ({D["fraud_by_type"]["ring"]:,} fraud-ring and {D["fraud_by_type"]["ato"]:,} account-takeover transactions), seed {D["seed"]}. '
    f'The generator also plants the hard negatives that make rules noisy: mid-window sign-ups, households sharing a device, customers switching phones and large one-off purchases. Test window: days 45-60, {M["n_transactions"]:,} transactions, {M["fraud_total"]} fraud.</p>'
    + "<h3>Ranking quality</h3>"
    + rank_tbl
    + fig_img("img/pr_curve.png", "Precision-recall: model vs rules baseline")
    + "<h3>Dollars</h3>"
    + chart_card(f'Net savings on {usd(DOL["test_fraud_exposure_usd"])} of fraud exposure', net_svg, "Costs: a missed fraud costs the order amount plus a $25 chargeback fee; a declined good customer costs $8 plus 3% of the order.")
    + dol_tbl
    + chart_card("Good customers declined", fd_svg, f'The cost-tuned model declines {1 - M["false_declines"] / RB["false_declines"]:.0%} fewer good customers than the rules. The rules are four rules an analyst would write on day one, defined on the same streaming features.')
    + fig_img("img/cost_curve.png", "Threshold vs total cost")
    + "<h3>Latency</h3>"
    + lat_tbl
    + f'<p>3,000 test transactions replayed through a live uvicorn server on localhost. Round trips were measured on a shared 8-core box under load from other jobs and are dominated by the HTTP stack, not scoring. Offline replay runs at about {R["throughput"]["offline_replay_events_per_sec"]:,} events per second on one core. '
    f'All {LAT["requests"]:,} replayed requests produced features identical to the offline matrix, with {LAT["online_offline_decision_agreement"]:.0%} decision agreement.</p>'
    + f'<p>Label-delay check: training only on labels that had matured gives PR-AUC {ab["pr_auc_with_maturity_gap"]:.3f}, versus {ab["pr_auc_training_to_cutoff"]:.3f} when training all the way to the label cutoff.</p>'
    + "<h3>Limits</h3>"
    + '<ul class="tight">'
    + "<li>Timing numbers move between runs; model and dollar figures reproduce exactly on a clean rerun.</li>"
    + "<li>Absolute metrics are optimistic versus real traffic; the relative comparisons (model vs rules, maturity gap, cost-tuned vs fixed rate) are the point.</li>"
    + "<li>Round-trip latency was measured on a shared box under load and is dominated by the HTTP stack, not scoring.</li>"
    + "</ul>",
    "All data is synthetic: generated transactions with planted fraud rings and account takeovers. No real records are used.",
    synthetic=True,
)
body += section(
    "run",
    "Run it",
    code(
        "git clone https://github.com/cdtalley/realtime-payment-fraud.git\n"
        "cd realtime-payment-fraud\n"
        "python -m venv .venv && source .venv/bin/activate\n"
        'pip install -e ".[dev]"\n\n'
        "make benchmark   # seed 42; writes docs/results.json and the charts"
    ),
)

html_text = page(
    repo="realtime-payment-fraud",
    title="realtime-payment-fraud: sub-millisecond scoring with a threshold priced in dollars",
    tagline="Catch fraud in under a millisecond of scoring time without blocking good customers.",
    lede="A streaming feature pipeline, graph features for fraud rings, a LightGBM model trained on late-arriving labels, and a decline threshold chosen by cost. Benchmarked against a four-rule baseline on synthetic transactions.",
    sections=body,
    desc="Real-time payment fraud scoring: streaming features, graph features, delayed-label training and a cost-tuned threshold. Synthetic data. By Drake Talley.",
    kicker="realtime-payment-fraud / live demo",
)
write_site(
    ROOT / "site",
    html_text,
    copy=[ROOT / "docs/pr_curve.png", ROOT / "docs/cost_curve.png"],
    root=ROOT / "docs",
)
print("wrote site/index.html", len(html_text), "bytes")
