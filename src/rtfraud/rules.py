"""Hand-written rules baseline, the kind most fraud teams start with.

The rules are fixed up front, written the way an analyst would write them, and
use the same streaming features as the model so the comparison is fair.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

RULES: dict[str, str] = {
    "velocity": "4 or more charges on the card in the last hour",
    "new_device_high_value": "new device for the account and amount over $500",
    "shared_device": "device already used by 3 or more accounts",
    "spend_spike": "amount more than 5 standard deviations above the card's average",
}


def rules_decline(features: pd.DataFrame) -> np.ndarray:
    """Boolean decline vector from the rule set in :data:`RULES`."""
    f = features
    return (
        (f["card_txn_1h"] >= 4)
        | ((f["device_new_for_account"] == 1) & (f["amount"] > 500))
        | (f["device_distinct_accounts"] >= 3)
        | (f["card_amount_zscore"] > 5)
    ).to_numpy()
