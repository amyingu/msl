"""Evaluate the paired holdout through fixed modality representatives and trained slots."""
from __future__ import annotations
import torch
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import accuracy_score, f1_score

def evaluate_complete_model(*, server, clients_by_id, representative_ids, test_payload, group_map, batch_size, device,
                            video_diagnostics=None, head_diagnostics=None):
    names = list(test_payload["modality_names"])
    modalities = [test_payload["modalities"][name] for name in names]
    lengths_data = test_payload.get("modality_lengths")
    lengths = [lengths_data[name].long() for name in names] if lengths_data is not None else []
    labels = test_payload["label"].long()
    loader = DataLoader(TensorDataset(*(modalities + lengths + [labels])), batch_size=int(batch_size), shuffle=False)
    states = {cid: c.encoder.training for cid, c in clients_by_id.items()}
    server_mode = server.training
    server.eval()
    for cid in representative_ids:
        clients_by_id[cid].encoder.eval()
    y_true, y_pred = [], []
    without_video = []
    head_scores = []
    if video_diagnostics is not None:
        video_index = names.index("video")
        video = modalities[video_index]
        if not lengths or not (lengths[video_index] == video.shape[1]).all():
            raise ValueError("constant-video diagnostics require full-length frame sequences")
        constant = (video == video[:, :1]).flatten(1).all(1)
    try:
        with torch.no_grad():
            for batch in loader:
                tokens = []
                gids = []
                for index, cid in enumerate(representative_ids):
                    client = clients_by_id[cid]
                    x = batch[index].to(device)
                    length = batch[len(names) + index].to(device) if lengths else None
                    h = client.encoder(x, length)
                    packed = bool(getattr(client.encoder, "packed_channel_output", False))
                    tokens.append(h if packed else server.project(h))
                    if group_map is not None:
                        gids.append(int(group_map[cid]))
                group_ids = None if group_map is None else torch.tensor(gids, dtype=torch.long, device=device)
                mask = torch.ones((len(batch[-1]), len(tokens)), dtype=torch.bool, device=device)
                packed_flags = [bool(getattr(clients_by_id[cid].encoder, "packed_channel_output", False)) for cid in representative_ids]
                if any(packed_flags) and not all(packed_flags):
                    raise ValueError("mixed packed and dense encoders cannot share one formal evaluation")
                if all(packed_flags):
                    logits = server(tokens, mask, group_ids)
                else:
                    projected = torch.stack(tokens, dim=1)
                    logits = server.forward_projected(projected, mask, group_ids)
                    if head_diagnostics is not None:
                        scores, _ = server.group_scores(projected, mask, group_ids)
                        head_scores.append(scores.cpu())
                    if video_diagnostics is not None:
                        keep = mask.clone()
                        keep[:, video_index] = False
                        reduced = server.forward_projected(projected, keep, group_ids)
                        without_video.extend(reduced.argmax(dim=1).cpu().tolist())
                y_true.extend(batch[-1].tolist())
                y_pred.extend(logits.argmax(dim=1).cpu().tolist())
    finally:
        server.train(server_mode)
        for cid in representative_ids:
            clients_by_id[cid].encoder.train(states[cid])
    if head_diagnostics is not None:
        head_diagnostics.update(logits=torch.cat(head_scores), labels=labels.cpu(),
                                slot_ids=group_ids.cpu(), modality_names=names)
    if video_diagnostics is not None:
        predictions = torch.tensor(y_pred)
        masked = torch.tensor(without_video)
        video_diagnostics.update(
            samples=len(y_true), constant_count=int(constant.sum()),
            constant_correct=int((predictions[constant] == labels[constant]).sum()),
            constant_masked_correct=int((masked[constant] == labels[constant]).sum()),
            mask_constant_accuracy=float(accuracy_score(y_true, torch.where(constant, masked, predictions).tolist())),
            mask_all_video_accuracy=float(accuracy_score(y_true, without_video)))
    return {"accuracy": float(accuracy_score(y_true, y_pred)),
            "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
            "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0))}
