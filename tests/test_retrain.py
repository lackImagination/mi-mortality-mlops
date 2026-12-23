from src.config import load_params
from src.retrain import promotion_gate


def test_promotion_gate_accepts_only_safe_candidate():
    config = load_params()["quality_gate"]
    current = {"pr_auc": 0.667, "roc_auc": 0.873, "recall": 0.667}
    equivalent = {"pr_auc": 0.670, "roc_auc": 0.870, "recall": 0.660}
    worse = {"pr_auc": 0.650, "roc_auc": 0.870, "recall": 0.660}
    approved, failed = promotion_gate(equivalent, current, config)
    assert approved and not failed
    approved, failed = promotion_gate(worse, current, config)
    assert not approved
    assert failed == ["pr_auc_not_worse"]
