"""Command line: ``powercast demo`` and ``powercast run data.csv``."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from powercast.ablation import ablate
from powercast.data import Market, read_csv, synthetic_market
from powercast.models import MODELS
from powercast.stats import MIN_ORIGINS, diebold_mariano
from powercast.walkforward import walk_forward

SIGNIFICANT = 0.05


def report(market: Market, refit_every: int) -> str:
    fc = walk_forward(market, refit_every=refit_every)
    ranked = sorted(fc.predictions, key=fc.mae)
    best = ranked[0]
    test_days = len(fc.y_true) // 24

    lines = [
        f"{market.days} days of hourly prices; walk-forward over the last {test_days} days, "
        f"refitting every {refit_every}",
        "",
        f"{'rank':>4}  {'model':<18} {'MAE':>7} {'RMSE':>7}   vs {best} (Diebold-Mariano)",
    ]
    for rank, name in enumerate(ranked, start=1):
        if name == best:
            verdict = "-"
        elif test_days < MIN_ORIGINS:
            verdict = f"fewer than {MIN_ORIGINS} forecast days"
        else:
            dm = diebold_mariano(fc.daily_loss(name), fc.daily_loss(best))
            probability = "p < 0.001" if dm.p_value < 0.001 else f"p = {dm.p_value:.3f}"
            verdict = probability + (
                "  (best is better)" if dm.p_value < SIGNIFICANT else "  (not distinguishable)"
            )
        lines.append(
            f"{rank:>4}  {name:<18} {fc.mae(name):>7.2f} {fc.rmse(name):>7.2f}   {verdict}"
        )

    ablation_model = next(name for name in ranked if not MODELS[name][1])
    full, rows = ablate(market, ablation_model, refit_every=refit_every)
    lines += ["", f"ablation for {ablation_model} (MAE {full:.2f} with every feature group):"]
    for r in rows:
        lines.append(f"  without {r.removed:<11} MAE {r.mae:>6.2f}   {r.change:+.2f}")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="powercast", description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    demo = sub.add_parser("demo", help="benchmark on a synthetic market")
    demo.add_argument("--days", type=int, default=420)
    run = sub.add_parser("run", help="benchmark on your CSV (price,load_forecast,wind_forecast)")
    run.add_argument("csv", type=Path)
    run.add_argument("--refit-every", type=int, default=14)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.command == "demo":
            print(report(synthetic_market(args.days), refit_every=14))
        else:
            print(report(read_csv(args.csv), args.refit_every))
    except (ValueError, OSError) as e:
        print(f"powercast: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
