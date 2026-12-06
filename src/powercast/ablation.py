"""Feature-group ablation: remove one group at a time and see what it cost."""

from __future__ import annotations

from dataclasses import dataclass

from powercast.data import Market
from powercast.features import GROUPS
from powercast.walkforward import walk_forward


@dataclass(frozen=True)
class AblationRow:
    removed: str
    mae: float
    change: float  # versus keeping every group; positive means the group helped


def ablate(
    market: Market, model: str, test_start_day: int | None = None, refit_every: int = 14
) -> tuple[float, list[AblationRow]]:
    """Returns the full-feature MAE and one row per removed group."""

    def mae_with(groups: tuple[str, ...]) -> float:
        fc = walk_forward(market, (model,), groups, test_start_day, refit_every)
        return fc.mae(model)

    full = mae_with(tuple(GROUPS))
    rows = []
    for group in GROUPS:
        kept = tuple(g for g in GROUPS if g != group)
        mae = mae_with(kept)
        rows.append(AblationRow(group, mae, mae - full))
    return full, sorted(rows, key=lambda r: -r.change)
