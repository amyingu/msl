"""Single-source discovery metrics."""
from MSL.training.evaluation import discovery_metrics


def exact_partition(metrics: dict) -> bool:
    return bool(
        int(metrics["estimated_Q"]) == int(metrics["true_Q"])
        and abs(float(metrics["ARI"]) - 1.0) < 1e-12
        and abs(float(metrics["NMI"]) - 1.0) < 1e-12
        and abs(float(metrics["hungarian_ACC"]) - 1.0) < 1e-12
    )


def q_accuracy(metrics: dict) -> bool:
    return int(metrics["estimated_Q"]) == int(metrics["true_Q"])
