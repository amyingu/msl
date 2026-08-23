"""Active CLI wrapper for discovery evaluation."""
import argparse
import inspect
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from MSL.discovery.config import DISCOVERY_METHODS
from MSL.discovery.auto_kmeans import run_auto_kmeans
from MSL.discovery.gmm_bic import run_gmm_bic
from MSL.discovery.isodata import canonical_isodata
from MSL.discovery.kmeans import run_kmeans
from MSL.partition.results import PROTOCOL_VERSION, discovery_calibration_root, discovery_fingerprint_root, discovery_method_root

compatibility_source = None


def implementation_source(method: str) -> str:
    impl = {
        "isodata": canonical_isodata,
        "auto_kmeans": run_auto_kmeans,
        "gmm_bic": run_gmm_bic,
        "kmeans_2": run_kmeans,
        "kmeans_3": run_kmeans,
        "kmeans_4": run_kmeans,
        "kmeans_5": run_kmeans,
    }[method]
    return str(Path(inspect.getsourcefile(impl) or "").resolve())


def aggregate(records: list[dict]) -> dict:
    groups = {}
    for record in records:
        key = (record.get("dataset"), record.get("method"))
        groups.setdefault(key, []).append(record)
    out = {}
    for (dataset, method), rows in groups.items():
        success = [row for row in rows if row.get("status") == "success"]
        item = {"count": len(success), "failed": len(rows) - len(success)}
        item["estimated_Q_values"] = [
            int(row.get("estimated_Q", row.get("Q_hat")))
            for row in success
            if row.get("estimated_Q", row.get("Q_hat")) is not None
        ]
        item["per_run_estimated_Q"] = [
            {
                "dataset": row.get("dataset"),
                "fold": row.get("fold"),
                "seed": int(row.get("seed")),
                "method": row.get("method"),
                "estimated_Q": int(row.get("estimated_Q", row.get("Q_hat"))),
            }
            for row in success
            if row.get("estimated_Q", row.get("Q_hat")) is not None
        ]
        for metric in ["estimated_Q", "abs_Q_error", "ARI", "NMI", "hungarian_ACC"]:
            source = {
                "estimated_Q": "Q_hat",
                "abs_Q_error": "cluster_count_error",
            }.get(metric)
            values = [
                float(row.get(metric, row.get(source) if source else None))
                for row in success
                if row.get(metric, row.get(source) if source else None) is not None
            ]
            item[f"{metric}_mean"] = float(statistics.mean(values)) if values else None
            item[f"{metric}_std"] = float(statistics.pstdev(values)) if len(values) > 1 else 0.0
        for metric in ["Q_hat", "M"]:
            values = [float(row[metric]) for row in success if metric in row]
            item[f"{metric}_mean"] = float(statistics.mean(values)) if values else None
            item[f"{metric}_std"] = float(statistics.pstdev(values)) if len(values) > 1 else 0.0
        out[f"{dataset}_{method}"] = item
    return out


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Active discovery evaluation entrypoint.")
    parser.add_argument("--method", choices=DISCOVERY_METHODS)
    parser.add_argument("--dataset", choices=["uci_har", "mhealth", "pamap2", "iemocap"])
    parser.add_argument("--results-root", default="results")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if args.dry_run:
        paths = {}
        datasets = [args.dataset] if args.dataset else ["uci_har", "mhealth", "pamap2", "iemocap"]
        methods = [args.method] if args.method else list(DISCOVERY_METHODS)
        for dataset in datasets:
            paths[dataset] = {}
            for method in methods:
                paths[dataset][method] = {
                    "input_fingerprint_root": str(discovery_fingerprint_root(dataset, args.results_root)),
                    "calibration_source": str(discovery_calibration_root(dataset, args.results_root)) if method == "isodata" else None,
                    "implementation_source": implementation_source(method),
                    "output_result_root": str(discovery_method_root(dataset, method, args.results_root)),
                    "manifest": {
                        "dataset": dataset,
                        "stage": "discovery_method",
                        "method": method,
                        "protocol_version": PROTOCOL_VERSION,
                        "uses_true_q": False,
                        "diagnostic_only": False,
                    },
                }
        return {"status": "dry_run_passed", "allowed_methods": list(DISCOVERY_METHODS), "paths": paths}
    raise SystemExit("Phase 2 evaluate.py is a normalized entrypoint skeleton; formal evaluation is not run in cleanup.")


if __name__ == "__main__":
    main()
