"""Turn fraud scores into approve/decline decisions priced in dollars.

A decline is not free. Blocking a good customer costs the margin on the order plus
the support call and the customers who never come back. Approving fraud costs the
full amount plus a chargeback fee. The threshold should minimize the sum, not
maximize accuracy or F1.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np


@dataclass(frozen=True)
class CostModel:
    """Dollar costs of each kind of mistake. Tune these to the business."""

    chargeback_fee: float = 25.0
    """Network/processor fee charged on every chargeback, on top of the lost goods."""
    friction_fixed: float = 8.0
    """Per false decline: support contact, retry, abandonment."""
    friction_rate: float = 0.03
    """Per false decline, as a fraction of the order: lost margin and churn risk."""

    def fraud_loss(self, amount: np.ndarray) -> np.ndarray:
        return amount + self.chargeback_fee

    def friction(self, amount: np.ndarray) -> np.ndarray:
        return self.friction_fixed + self.friction_rate * amount


@dataclass(frozen=True)
class PolicyOutcome:
    """Money and counts for one approve/decline policy on one set of transactions."""

    n_transactions: int
    n_declined: int
    fraud_caught: int
    fraud_total: int
    false_declines: int
    fraud_loss_prevented_usd: float
    fraud_loss_missed_usd: float
    friction_cost_usd: float
    net_savings_usd: float
    """Fraud loss prevented minus friction, versus approving everything."""

    @property
    def recall(self) -> float:
        return self.fraud_caught / self.fraud_total if self.fraud_total else 0.0

    @property
    def precision(self) -> float:
        return self.fraud_caught / self.n_declined if self.n_declined else 0.0

    @property
    def false_positive_rate(self) -> float:
        legit = self.n_transactions - self.fraud_total
        return self.false_declines / legit if legit else 0.0

    def to_dict(self) -> dict[str, float]:
        out: dict[str, float] = {k: round(v, 2) for k, v in asdict(self).items()}
        out["recall"] = round(self.recall, 4)
        out["precision"] = round(self.precision, 4)
        out["false_positive_rate"] = round(self.false_positive_rate, 5)
        return out


def evaluate_policy(
    declined: np.ndarray, y: np.ndarray, amount: np.ndarray, cost: CostModel
) -> PolicyOutcome:
    """Score a boolean decline vector against ground truth in dollars."""
    declined = np.asarray(declined, dtype=bool)
    fraud = np.asarray(y).astype(bool)
    amount = np.asarray(amount, dtype=float)
    loss = cost.fraud_loss(amount)
    prevented = float(loss[declined & fraud].sum())
    missed = float(loss[~declined & fraud].sum())
    friction = float(cost.friction(amount)[declined & ~fraud].sum())
    return PolicyOutcome(
        n_transactions=len(fraud),
        n_declined=int(declined.sum()),
        fraud_caught=int((declined & fraud).sum()),
        fraud_total=int(fraud.sum()),
        false_declines=int((declined & ~fraud).sum()),
        fraud_loss_prevented_usd=prevented,
        fraud_loss_missed_usd=missed,
        friction_cost_usd=friction,
        net_savings_usd=prevented - friction,
    )


def cost_curve(
    scores: np.ndarray, y: np.ndarray, amount: np.ndarray, cost: CostModel, n_grid: int = 400
) -> tuple[np.ndarray, np.ndarray]:
    """Total cost (missed fraud + friction) for each candidate threshold."""
    scores = np.asarray(scores, dtype=float)
    fraud = np.asarray(y).astype(bool)
    loss = cost.fraud_loss(np.asarray(amount, dtype=float))
    fric = cost.friction(np.asarray(amount, dtype=float))
    # Candidate thresholds: dense where the scores are, including the extremes.
    grid = np.unique(np.quantile(scores, np.linspace(0.0, 1.0, n_grid)))
    grid = np.concatenate([grid, [np.nextafter(scores.max(), np.inf)]])
    totals = np.empty(len(grid))
    for i, t in enumerate(grid):
        declined = scores >= t
        totals[i] = loss[~declined & fraud].sum() + fric[declined & ~fraud].sum()
    return grid, totals


def choose_threshold(
    scores: np.ndarray, y: np.ndarray, amount: np.ndarray, cost: CostModel
) -> float:
    """Threshold that minimizes total dollar cost on a labeled validation window."""
    grid, totals = cost_curve(scores, y, amount, cost)
    return float(grid[int(np.argmin(totals))])
