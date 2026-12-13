# realtime-payment-fraud

**[Live demo: https://realtime-payment-fraud.vercel.app](https://realtime-payment-fraud.vercel.app)** (results from this repo's committed synthetic-data run)

[![Live demo page: top of the page, desktop](docs/demo-screenshot.png)](https://realtime-payment-fraud.vercel.app)

![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

**Catch fraudulent payments in under a millisecond of scoring time without blocking good customers.**

Every card-not-present payment gets one synchronous decision: approve or decline. Approve a stolen card and the business eats the goods, the refund and a chargeback fee. Decline a real customer and it loses the order, pays for the support call and often loses the customer. This repo is a runnable scoring system for that decision: a streaming feature pipeline with an online store, graph features that expose fraud rings, a LightGBM model trained the way chargeback labels actually arrive, a FastAPI endpoint, and a decline threshold priced in dollars.

On a 154,644-transaction synthetic stream, the cost-tuned model catches **92% of fraud while declining 0.64% of good customers**, and saves **$101,037 more than a hand-written rules baseline** over the 15-day test window, with **0.19 ms p50 / 0.41 ms p99** scoring time inside the service.

![Precision-recall: model vs rules baseline](docs/pr_curve.png)

## In plain language

Every card payment needs an instant approve-or-decline decision. Decline too little and the company pays for fraud, decline too much and it loses good customers. This project scores each payment in under a millisecond and sets the decline cutoff by dollar cost instead of a generic accuracy score. On 154,644 synthetic transactions it caught 92% of fraud while declining 0.64% of good customers, and saved $101,037 more than a hand-written rules baseline over a 15-day test window. All of the data is synthetic.

## Who it's for

| Buyer | The problem in their words |
|---|---|
| **Fintechs and neobanks** | "Our rules engine either lets card testers through or blocks our best customers." |
| **Marketplaces** | "Fraud rings open mule accounts and cycle stolen cards through a handful of devices." |
| **Banks and card issuers** | "We need a score on the authorization path inside our latency budget, and a decline policy we can defend in dollars." |
| **Payment processors and PSPs** | "Merchants want lower chargeback rates without higher false-decline rates." |

## Production context

Drake Talley has shipped fraud detection in two very different settings, and this repo packages the patterns that mattered in both:

- **Federal fraud detection:** built fraud detection pipelines in a **20 TB+** environment that delivered a **30% gain in detection accuracy**.
- **US Bank (via Infosys):** built fraud models that ran on US Bank's **live payment scoring path**, where every feature had to be computable inside the authorization window.

Those are results from production work, not from this repository. Everything under [Results](#results-synthetic-data) comes from running this code on synthetic data.

Related: [fraud-agent-orchestrator](https://github.com/cdtalley/fraud-agent-orchestrator) handles what happens *after* a transaction is flagged (multi-agent triage, policy-as-code and a hash-chained audit trail). [leakage-audit](https://github.com/cdtalley/leakage-audit) catches the kind of post-outcome features this repo is designed to never create.

---

## Architecture

```mermaid
flowchart LR
    subgraph Online["Online: per authorization request"]
        REQ["POST /score<br/>transaction"] --> FE["FeatureEngine.compute<br/>velocity, merchant, graph"]
        FE --> M["LightGBM<br/>single-thread predict"]
        M --> D{"score >= cost-tuned<br/>threshold?"}
        D -->|yes| DEC["decline"]
        D -->|no| APP["approve"]
        FE --> UPD["FeatureEngine.update<br/>fold txn into state"]
    end

    STORE[("Online store<br/>in-memory or Redis")] <--> FE
    UPD --> STORE

    subgraph Offline["Offline: training"]
        HIST["Historical stream"] --> REPLAY["Replay through the<br/>same FeatureEngine"]
        CB["Chargebacks<br/>(arrive days to weeks later)"] --> LBL["Labels as known<br/>on training date"]
        REPLAY --> TRAIN["Time-based split<br/>+ maturity gap"]
        LBL --> TRAIN
        TRAIN --> TUNE["Threshold that minimizes<br/>missed fraud + friction $"]
    end

    TUNE --> M
```

**One feature code path.** Training features come from replaying history through the exact `FeatureEngine` the API calls per request. The benchmark replays 3,000 test transactions through the live HTTP service and compares every feature with the offline matrix: **0 mismatches, 100% decision agreement**. The test suite also checks that the Redis-backed store produces identical features to the in-memory store.

**Compute, then update.** Each event's features describe only what was known before it arrived. A transaction can never see itself, which is the streaming version of point-in-time correctness.

### Features (21)

| Group | Features | What it catches |
|---|---|---|
| Velocity windows | charges on the card in 1h / 24h, card spend in 24h, account charges in 24h, device charges in 1h, seconds since the card's last charge | card testing, burst spending after a takeover |
| Behavioural baselines | card amount z-score (Welford running stats), lifetime card/account counts, new device for this account, distinct devices per account and per card | account takeover from a new device, spend spikes |
| Merchant aggregates | merchant charges in 24h, amount relative to the merchant's running mean, merchant category | out-of-pattern baskets at risky merchants |
| Graph | distinct accounts and cards per device (degree), size of the connected component over the account-card-device graph (incremental union-find) | fraud rings: stolen cards and mule accounts collapse into one large component through shared devices |

`component_size` is the single most important feature by gain, followed by `card_txn_1h` and `amount_to_merchant_mean`.

## Labels arrive late: training that respects it

Fraud is confirmed by chargebacks, which arrive days or weeks after the purchase, and some fraud is never disputed. On the training date, recent fraud still looks legitimate.

```
day 0 ──────────── 30 ───── 36 ─────────── 45 ──────────────── 60
    |    train      | valid |  maturity    |  test (deployed)  |
                            |  gap         ^ training date
```

Share of true fraud whose chargeback is visible on the training date (day 45):

| Window | Fraud labels visible |
|---|---:|
| Train (days 0-30) | 92.3% |
| Validation (days 30-36) | 67.2% |
| Gap (days 36-45), not used | 14.7% |

Training on the gap would teach the model that 85% of recent fraud is legitimate, so it is dropped. Ablation on the same test window: PR-AUC **0.914** with the maturity gap versus **0.902** when training right up to the training date. The test window is scored against ground truth, which only a synthetic dataset can provide.

## A threshold priced in dollars

The decline threshold minimizes `missed fraud loss + false-decline friction` on the validation window, with costs set in `CostModel`:

| Cost | Default |
|---|---|
| Fraud approved | order amount + $25 chargeback fee |
| Good customer declined | $8 (support, retry, abandonment) + 3% of the order (margin, churn risk) |

![Threshold vs total cost](docs/cost_curve.png)

Change the costs and the threshold moves: the test suite asserts that pricier friction raises it.

## Results (synthetic data)

All numbers come from `make benchmark` (seed 42) and are saved to [`docs/results.json`](docs/results.json). The data is **154,644 synthetic transactions** over 60 days from 6,000 customers (no real records), with 1.4% fraud: 1,127 fraud-ring transactions and 1,045 account-takeover transactions. The generator also plants the hard negatives that make rules noisy: customers who sign up mid-window, households sharing a device, customers switching phones, and large one-off purchases.

**Ranking quality, test window (days 45-60, 44,456 transactions, 758 fraud):**

| Metric | Value |
|---|---:|
| PR-AUC | **0.914** (base rate 0.017) |
| ROC-AUC | 0.996 |
| Recall at 1% false-positive rate | **94.6%** |
| Recall at 0.1% false-positive rate | 71.1% |

**Dollars, same test window ($253,665 of fraud exposure):**

| Policy | Fraud caught | Good customers declined | Fraud loss prevented | Friction cost | **Net savings** |
|---|---:|---:|---:|---:|---:|
| Rules baseline (4 rules) | 52.8% | 1,240 (2.84%) | $156,856 | $26,931 | $129,924 |
| **Model, cost-tuned threshold** | **92.1%** | **281 (0.64%)** | $234,659 | $3,698 | **$230,961** |
| Model at the rules' decline rate | 97.2% | 1,240 (2.84%) | $249,149 | $15,965 | $233,184 |

The cost-tuned model saves **$101,037 more than the rules** and declines **77% fewer good customers**. The rules baseline is four rules an analyst would write on day one (velocity, new device plus high value, shared device, spend spike), defined in [`rules.py`](src/rtfraud/rules.py) on the same streaming features.

**Latency** (3,000 test transactions replayed through a live uvicorn server on localhost, keep-alive client):

| | p50 | p95 | p99 |
|---|---:|---:|---:|
| Scoring inside the service (features + model + decision) | **0.19 ms** | 0.23 ms | 0.41 ms |
| Client round trip over HTTP | 4.9 ms | 15.4 ms | 20.0 ms |

Round-trip times were measured on a shared 8-core box under load from other jobs and are dominated by the HTTP stack, not scoring. Offline replay runs at about 10,500 events per second on one core. Environment: Python 3.12, LightGBM 4.7.0, scikit-learn 1.9.1, pandas 3.1.2. A clean rerun on Python 3.13 reproduced every model and dollar figure exactly; only the timing numbers move between runs.

## Tradeoffs

| Decision | Why | What it costs |
|---|---|---|
| One `FeatureEngine` for training and serving | Training/serving skew is impossible by construction, and parity is tested | Offline feature building is a sequential replay (~10.5k events/s per core), not a vectorized batch job; at 20 TB scale you would shard the replay by entity |
| Exact sliding windows stored per entity | Exact counts, simple to reason about and test | Memory grows with per-entity event rate; very hot merchants would want bucketed or approximate windows |
| Incremental union-find for graph features | O(α(n)) per event, works in the request path | Components only merge, never split; a production system would age out stale edges or rebuild periodically |
| Maturity gap instead of training on recent data | Avoids teaching the model that undisputed fraud is legitimate | The newest 9 days of patterns are not in the model; a weekly retrain keeps that lag bounded |
| Single global threshold tuned on validation | Robust, auditable, one number to explain to a risk committee | Validation labels are only 67% mature, so the threshold leans conservative: on test, declining at the rules' rate would save $2,223 more but decline 4.4x as many good customers. Amount-aware thresholds are a natural extension |
| In-memory store by default, Redis optional | Zero-dependency local runs; Redis lets several workers share state | Compute-then-update is atomic per process (a lock), not across workers; multi-worker Redis needs per-entity locking or a single-writer stream |
| Synthetic data | Ground truth for every transaction and chargeback timing | Absolute metrics are optimistic versus real traffic; the relative comparisons (model vs rules, gap vs no gap, cost-tuned vs fixed rate) are the point |

## Quickstart

```bash
git clone https://github.com/cdtalley/realtime-payment-fraud.git
cd realtime-payment-fraud
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

# ~1-2 min: generate data, train, tune, compare, time; writes docs/ and artifacts/model
make benchmark   # or: python -m rtfraud benchmark --out docs --model-dir artifacts/model
# FastAPI on http://127.0.0.1:8000
make serve       # or: python -m rtfraud serve --model-dir artifacts/model
```

Score a transaction from another terminal:

```bash
curl -s -X POST "http://127.0.0.1:8000/score?return_features=true" \
  -H "Content-Type: application/json" -d @examples/score_request.json
```

```json
{"txn_id": 900001, "score": 0.0293, "threshold": 0.0757, "decision": "approve", "latency_ms": 0.59,
 "features": {"amount": 1249.99, "device_new_for_account": 1.0, "component_size": 3.0, "...": "21 features in total"}}
```

(Trimmed. A freshly started server has no history for that card, so velocity and graph features are empty and the score depends only on the amount, merchant and time. Send the same card a few more times and watch `card_txn_1h` and the score climb.)

Share online state across workers with Redis:

```bash
pip install -e ".[redis]"
RTFRAUD_REDIS_URL=redis://localhost:6379/0 make serve
```

Other commands:

```bash
rtfraud generate --out data/transactions.csv   # write the synthetic stream
rtfraud benchmark --accounts 2000 --seed 7     # smaller or different run
```

From Python:

```python
from rtfraud import FeatureEngine, FraudModel, Transaction

engine = FeatureEngine()  # or FeatureEngine(RedisStore.from_url(...))
model = FraudModel.load("artifacts/model")
txn = Transaction(
    txn_id=1,
    ts=3_888_000.0,
    account_id=17,
    card_id=25,
    device_id=990001,
    merchant_id=12,
    merchant_category=5,
    amount=1249.99,
)
features = engine.process(txn)  # compute, then update
decline = model.score(features) >= model.threshold
```

## Project structure

```
realtime-payment-fraud/
├── src/rtfraud/
│   ├── synthetic.py   # transaction stream: fraud rings, account takeover, delayed chargebacks
│   ├── store.py       # Store protocol, InMemoryStore, RedisStore
│   ├── features.py    # FeatureEngine: velocity, merchant and graph features (compute -> update)
│   ├── model.py       # time split, label maturity, LightGBM training, FraudModel save/load
│   ├── decision.py    # CostModel, dollar-priced policy evaluation, threshold search
│   ├── rules.py       # hand-written rules baseline
│   ├── api.py         # FastAPI scoring service
│   ├── benchmark.py   # end-to-end benchmark, writes docs/results.json
│   ├── plots.py       # README charts
│   └── cli.py         # rtfraud benchmark | serve | generate
├── tests/             # pytest: generator, windows, graph, Redis parity, costs, API parity, e2e
├── examples/          # sample /score request
├── docs/              # results.json and charts produced by the benchmark
├── Makefile
└── pyproject.toml
```

## Development

```bash
make test    # pytest (26 tests)
make lint    # ruff check + ruff format --check
```

## License

MIT. Built by [Drake Talley](https://github.com/cdtalley).
