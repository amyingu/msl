from msl.d2d.binding_mask import apply_prefix_workload
from msl.split_learning.binding import WeakBatch
import torch


def test_prefix_workload_keeps_fusion_rows_and_masks_tail():
    labels = torch.arange(8)
    samples = [torch.ones(8, 2), torch.ones(8, 2)]
    mask = torch.ones(8, 2, dtype=torch.bool)
    weak = WeakBatch(["a", "b"], [0], {0: 8}, samples, labels, [None, None], mask, False)
    out = apply_prefix_workload(weak, {"a": 3, "b": 8})
    assert out.labels.shape[0] == 8
    assert out.samples[0].shape[0] == 3
    assert out.samples[1].shape[0] == 8
    assert bool(out.mask[:3, 0].all())
    assert not bool(out.mask[3:, 0].any())
    assert bool(out.mask[:, 1].all())
