"""Independent scheduling-only SL probe; never writes original experiments."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import statistics
import sys
import time
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from MSL.partition.runtime import read_true_modality, reconstruct_test_payload
from MSL.training.binding import CommonLabelBinder
from MSL.training.client_token_evaluation import evaluate_client_token_panel
from MSL.training.config import build_stage3_config
from MSL.training.data import load_stage3_artifacts, seed_all, stable_seed, group_prototypes_from_assignments
from MSL.training.logging import write_csv, write_json
from MSL.training.models import Stage3Server
from MSL.training.scheduling import FixedBudgetGroupRoundRobinScheduler, RandomScheduler, canonicalize_groups
from MSL.training.split_learning import split_learning_step

# This script directory is separate from production modules.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from evaluation_rng import preserve_rng_if_changed

CONDITIONS = ("correct", "wrong", "random", "isodata")
PROTOCOL = "scheduling_only_shared_panels_v1"


def wrong_groups(truth, seed=20260917):
    """Shuffle memberships, not names; preserve true cluster size histogram."""
    ids = sorted(truth)
    labels = [int(truth[c][0]) for c in ids]
    random.Random(seed).shuffle(labels)
    groups = dict(zip(ids, labels))
    # A mere cluster-label permutation is not a wrong partition.
    assert any(len({truth[c][0] for c in ids if groups[c] == g}) > 1 for g in set(labels))
    return groups


def common_panels(truth, budget, seed=90210):
    """Full-coverage panels, identical across conditions; all clients rotated."""
    q = len({v[0] for v in truth.values()})
    if budget != q:
        raise ValueError("initial probe requires B=true modality count")
    groups = {c: int(v[0]) for c, v in truth.items()}
    counts = Counter(groups.values())
    if len(set(counts.values())) != 1:
        raise ValueError("probe assumes equally sized modality banks")
    scheduler = FixedBudgetGroupRoundRobinScheduler(groups, budget, seed)
    return [scheduler.sample_round() for _ in range(max(counts.values()))]


def model_digest(server, clients):
    h = hashlib.sha256()
    for name, model in [("server", server)] + [(c.client_id, c.encoder) for c in clients]:
        for key, value in model.state_dict().items():
            h.update((name + key).encode())
            h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def fusion_context(mode, condition, truth, clients, fingerprints):
    selected = condition if mode == "matched" else mode
    if selected in ("singleton", "random"):
        return "random", {}, {}
    groups = ({c: int(v[0]) for c, v in truth.items()} if selected == "correct" else
        wrong_groups(truth) if selected == "wrong" else
        {c.client_id: c.pred_cluster for c in clients})
    groups = canonicalize_groups(groups)
    return "ours", groups, group_prototypes_from_assignments(fingerprints, groups)


def run(args, condition, *, protocol_extra=None, make_binder=None, after_load=None):
    out = Path(args.output_root) / args.dataset / args.unit / f"B{args.budget}" / f"seed_{args.seed}" / condition
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"refusing to overwrite: {out}")
    cfg = build_stage3_config(dataset=args.dataset, unit=args.unit, clients_per_modality=10,
        scheduler="ours", discovery_method="isodata", clients_per_round=args.budget,
        seed=args.seed, global_rounds=args.rounds, eval_every=args.eval_every,
        output_root=args.output_root, requested_device=args.device, resolved_device=args.device)
    device = torch.device(args.device)
    artifacts = load_stage3_artifacts(cfg, device)
    if after_load is not None:
        after_load(artifacts, cfg)
    clients = {c.client_id: c for c in artifacts.clients}
    truth = read_true_modality(Path(cfg.stage1_dir) / "true-modality.csv")
    true_groups = {c: int(v[0]) for c, v in truth.items()}
    groups = (true_groups if condition == "correct" else wrong_groups(truth) if condition == "wrong"
        else {c.client_id: c.pred_cluster for c in artifacts.clients})
    scheduler = (RandomScheduler(sorted(clients), args.budget, args.seed) if condition == "random" else
        FixedBudgetGroupRoundRobinScheduler(groups, args.budget, args.seed))
    panels = common_panels(truth, args.budget)
    fusion_scheduler, fusion_groups, fusion_prototypes = fusion_context(
        args.fusion_groups, condition, truth, artifacts.clients, artifacts.standardized_fingerprints)
    binder = (make_binder(cfg.batch_size, args.seed, artifacts, cfg)
              if make_binder is not None else CommonLabelBinder(cfg.batch_size, args.seed))
    seed_all(stable_seed(args.seed, "server", args.dataset, args.unit, "group_attention"))
    server = Stage3Server(cfg.fusion, artifacts.num_classes, cfg.dropout, fingerprint_dim=artifacts.fingerprint_dim).to(device)
    optimizer = torch.optim.AdamW(server.parameters(), lr=cfg.server_lr, weight_decay=cfg.weight_decay)
    test_payload = reconstruct_test_payload(cfg.stage1_dir, Path.cwd())
    initial_digest = model_digest(server, artifacts.clients)
    protocol = {"protocol": ("full_sl_rng_isolated_v3" if args.eval_rng == "conditional" else
        PROTOCOL if args.fusion_groups == "singleton" else "full_sl_shared_panels_v2"),
        "condition": condition, "base_config": cfg.to_dict(),
        "evaluation_rng": args.eval_rng,
        "fusion": args.fusion_groups, "fusion_assignments": fusion_groups,
        "panels": panels, "panel_seed": 90210, "wrong_partition_seed": 20260917,
        "scheduling_groups": None if condition == "random" else groups,
        "initial_model_sha256": initial_digest, "thresholds": [0.5, 0.6, 0.7, 0.8],
        "timing": "single_GPU_sequential_training_only_excludes_eval_loading_network",
        "scope": "neural_SL_controlled_probe_no_D2D",
        "test_selection": "fixed_rounds_no_early_stopping_no_test_based_tuning"}
    if protocol_extra is not None:
        protocol['experiment'] = protocol_extra
    out.mkdir(parents=True)
    write_json(out / "protocol.json", protocol)
    curves, steps, panels_rows = [], [], []
    training_seconds, updates = 0., 0

    def evaluate(round_index):
        metrics = []
        for index, panel in enumerate(panels):
            kwargs = dict(server=server, clients_by_id=clients, panel_client_ids=panel,
                true_modality=truth, scheduler_name=fusion_scheduler, static_groups=fusion_groups, static_prototypes=fusion_prototypes,
                fingerprint_dim=artifacts.fingerprint_dim, test_payload=test_payload,
                batch_size=cfg.batch_size, device=device)
            if args.eval_rng == "conditional":
                with patch("MSL.training.client_token_evaluation.preserve_rng_state", preserve_rng_if_changed):
                    m = evaluate_client_token_panel(**kwargs)
            else:
                m = evaluate_client_token_panel(**kwargs)
            metrics.append(m)
            panels_rows.append({"round": round_index, "panel": index, **m})
        row = {"round": round_index, "updates": updates, "training_seconds": training_seconds,
            **{k: statistics.mean(m[k] for m in metrics) for k in ("accuracy", "macro_f1", "weighted_f1")},
            "panel_accuracy_std": statistics.pstdev(m["accuracy"] for m in metrics)}
        curves.append(row)
        write_csv(out / "convergence.csv", curves, list(row))
        print(f"{condition} seed={args.seed} round={round_index}: acc={row['accuracy']:.4f} f1={row['macro_f1']:.4f} train_s={training_seconds:.2f}", flush=True)

    evaluate(0)
    for round_index in range(1, args.rounds + 1):
        sync(device)
        started = time.perf_counter()
        ids = scheduler.sample_round()
        weak = binder.bind([clients[c] for c in ids])
        if fusion_scheduler == "random":
            gids = torch.arange(len(ids), device=device)
            prototypes = torch.zeros(len(ids), artifacts.fingerprint_dim, device=device)
        else:
            gids = torch.tensor([fusion_groups[c] for c in ids], device=device)
            prototypes = torch.stack([fusion_prototypes[fusion_groups[c]] for c in ids]).to(device)
        step = split_learning_step(server, optimizer, clients, weak, None, cfg.max_grad_norm,
            group_ids=gids, group_prototypes=prototypes)
        sync(device)
        elapsed = time.perf_counter() - started
        training_seconds += elapsed
        updates += int(step is not None)
        if step is not None:
            if set(step.updated_client_ids) != set(ids):
                raise RuntimeError("SL client update membership mismatch")
            if not all(torch.isfinite(torch.tensor(g)).item() for g in step.cut_grad_norms):
                raise FloatingPointError("nonfinite client cut gradient")
        covered = len({true_groups[c] for c in ids})
        steps.append({"round": round_index, "client_ids": json.dumps(ids), "loss": None if step is None else step.loss,
            "seconds": elapsed, "full_modality_coverage": int(covered == len(set(true_groups.values()))),
            "num_modalities": covered, "updates": int(step is not None),
            "updated_client_ids": json.dumps([] if step is None else step.updated_client_ids),
            "cut_gradient_norms": json.dumps([] if step is None else step.cut_grad_norms),
            "skipped_binding": int(weak.skipped_no_common_labels),
            "shared_windows": getattr(weak, "shared_windows", "")})
        if round_index % args.eval_every == 0 or round_index == args.rounds:
            evaluate(round_index)
    write_csv(out / "training.csv", steps, list(steps[0]))
    write_csv(out / "panel_metrics.csv", panels_rows, list(panels_rows[0]))
    crossings = {}
    for threshold in protocol["thresholds"]:
        first = next((r for r in curves if r["accuracy"] >= threshold), None)
        sustained = next((r for i, r in enumerate(curves[:-1])
            if r["accuracy"] >= threshold and curves[i+1]["accuracy"] >= threshold), None)
        crossings[str(threshold)] = {"first": first, "two_consecutive": sustained}
    final = {**curves[-1], "protocol": protocol["protocol"], "condition": condition,
        "full_modality_coverage_rate": statistics.mean(r["full_modality_coverage"] for r in steps),
        "time_to_accuracy": crossings, "completed": True}
    torch.save({"server": server.state_dict(), "clients": {c.client_id: c.encoder.state_dict() for c in artifacts.clients},
        "protocol": protocol}, out / "checkpoint_final.pt")
    write_json(out / "metrics_final.json", final)
    return final


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="pamap2")
    p.add_argument("--unit", default="fold_08")
    p.add_argument("--budget", type=int, default=3)
    p.add_argument("--seed", type=int, default=101)
    p.add_argument("--rounds", type=int, default=200)
    p.add_argument("--eval-every", type=int, default=20)
    p.add_argument("--device", default="cuda")
    p.add_argument("--output-root", default="results-validation/scheduling-only-v1")
    p.add_argument("--condition", choices=CONDITIONS, required=True)
    p.add_argument("--fusion-groups", choices=("singleton", "matched", "correct", "wrong", "isodata"), default="singleton")
    p.add_argument("--eval-rng", choices=("original", "conditional"), default="original")
    args = p.parse_args()
    if args.rounds <= 0 or args.eval_every <= 0:
        p.error("rounds and eval-every must be positive")
    if args.fusion_groups != "singleton" and args.output_root == "results-validation/scheduling-only-v1":
        p.error("full/factorial fusion requires a separate --output-root")
    if args.eval_rng != "original" and args.output_root in ("results-validation/scheduling-only-v1", "results-validation/full-framework-v2"):
        p.error("RNG correction requires a separate --output-root")
    torch.set_num_threads(4)
    run(args, args.condition)


if __name__ == "__main__":
    main()
