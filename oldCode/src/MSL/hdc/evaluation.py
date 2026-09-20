"""Cache only frozen test tokens; reuse formal panels and trainable server intact."""

import torch
from MSL.training.client_token_evaluation import (
    _metrics, build_client_token_panels, panel_composition, panel_fusion_inputs,
)
from MSL.training.evaluation import preserve_rng_state
from MSL.training.trainer import _panel_seed


class FrozenPanelEvaluation:
    def __init__(self, cfg, artifacts, truth, test_payload, groups, prototypes, device):
        self.cfg, self.device = cfg, device
        clients = {c.client_id: c for c in artifacts.clients}
        self.panel = build_client_token_panels(scheduler_name=cfg.scheduler, clients=artifacts.clients,
            true_modality=truth, clients_per_round=cfg.clients_per_round, seed=_panel_seed(cfg), num_panels=1)[0]
        self.groups, self.prototypes = panel_fusion_inputs(self.panel, scheduler_name=cfg.scheduler,
            static_groups=groups, static_prototypes=prototypes, fingerprint_dim=artifacts.fingerprint_dim, device=device)
        self.composition = panel_composition(self.panel, clients_by_id=clients, true_modality=truth)
        self.labels = test_payload["label"].long().cpu()
        self.tokens = []
        with preserve_rng_state(), torch.no_grad():
            for cid in self.panel:
                name = truth[cid][1]
                samples = test_payload["modalities"][name]
                lengths = test_payload.get("modality_lengths", {}).get(name)
                encoded = []
                for start in range(0, len(samples), cfg.batch_size):
                    stop = start + cfg.batch_size
                    xb = samples[start:stop].to(device)
                    lb = None if lengths is None else lengths[start:stop].to(device)
                    encoded.append(clients[cid].encoder(xb, lb).cpu())
                self.tokens.append(torch.cat(encoded))
        self.packed = bool(getattr(clients[self.panel[0]].encoder, "packed_channel_output", False))
        if not self.packed:
            self.tokens = torch.stack(self.tokens, dim=1)

    def evaluate(self, server):
        was_training = server.training
        server.eval()
        predictions = []
        try:
            with preserve_rng_state(), torch.no_grad():
                for start in range(0, len(self.labels), self.cfg.batch_size):
                    stop = min(start + self.cfg.batch_size, len(self.labels))
                    tokens = ([t[start:stop].to(self.device) for t in self.tokens] if self.packed
                        else self.tokens[start:stop].to(self.device))
                    mask = torch.ones((stop - start, len(self.panel)), dtype=torch.bool, device=self.device)
                    logits = server(tokens, mask, self.groups, self.prototypes)
                    predictions.extend(logits.argmax(-1).cpu().tolist())
        finally:
            server.train(was_training)
        metrics = _metrics(self.labels.tolist(), predictions)
        return {**metrics, "num_panels": 1, "accuracy_std": 0.0, "macro_f1_std": 0.0,
            "weighted_f1_std": 0.0,
            "full_coverage_panel_fraction": float(self.composition["full_true_modality_coverage"]),
            "mean_num_true_modalities": float(self.composition["num_true_modalities"])}
