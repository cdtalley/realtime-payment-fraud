"""Command line: ``rtfraud benchmark``, ``rtfraud serve``, ``rtfraud generate``."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence

from rtfraud.synthetic import SimConfig, generate_transactions


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="rtfraud", description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("benchmark", help="generate data, train, tune, compare and time")
    b.add_argument("--out", default="docs", help="where to write results.json and charts")
    b.add_argument("--model-dir", default="artifacts/model")
    b.add_argument("--seed", type=int, default=42)
    b.add_argument("--accounts", type=int, default=SimConfig.n_accounts)
    b.add_argument("--no-plots", action="store_true")

    s = sub.add_parser("serve", help="run the scoring API with uvicorn")
    s.add_argument("--model-dir", default="artifacts/model")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8000)

    g = sub.add_parser("generate", help="write the synthetic transaction stream to CSV")
    g.add_argument("--out", default="data/transactions.csv")
    g.add_argument("--seed", type=int, default=42)
    g.add_argument("--accounts", type=int, default=SimConfig.n_accounts)

    args = parser.parse_args(argv)

    if args.cmd == "benchmark":
        from rtfraud.benchmark import BenchmarkConfig, run_benchmark

        cfg = BenchmarkConfig(sim=SimConfig.scaled(args.accounts, seed=args.seed))
        results = run_benchmark(
            cfg, out_dir=args.out, model_dir=args.model_dir, plots=not args.no_plots
        )
        summary = {
            "test_metrics": results["test_metrics"],
            "net_savings_usd": {
                "model": results["dollars"]["model_cost_tuned"]["net_savings_usd"],
                "rules": results["dollars"]["rules_baseline"]["net_savings_usd"],
            },
            "server_latency_ms": results["latency"]["server_ms"],
            "online_offline_feature_mismatches": results["latency"][
                "online_offline_feature_mismatches"
            ],
        }
        print(json.dumps(summary, indent=2))
        return 0

    if args.cmd == "serve":
        import os

        import uvicorn

        os.environ["RTFRAUD_MODEL_DIR"] = args.model_dir
        from rtfraud.api import create_app

        uvicorn.run(create_app(), host=args.host, port=args.port)
        return 0

    from pathlib import Path

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df = generate_transactions(SimConfig.scaled(args.accounts, seed=args.seed))
    df.to_csv(out, index=False)
    print(f"wrote {len(df):,} transactions ({df['is_fraud'].mean():.2%} fraud) to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
