import numpy as np
import pytest


def test_compact_cnn_handles_padded_variable_channel_counts():
    torch = pytest.importorskip("torch")
    from neurosignal.deep_learning import CompactEEGCNN

    rng = np.random.default_rng(7)
    batch = np.zeros((2, 3, 3072), dtype=np.float32)
    batch[0, :2] = rng.normal(size=(2, 3072)).astype(np.float32)
    batch[1] = rng.normal(size=(3, 3072)).astype(np.float32)
    model = CompactEEGCNN()
    logits = model(torch.from_numpy(batch))
    assert logits.shape == (2,)
    assert torch.isfinite(logits).all()
    logits.sum().backward()
    assert next(model.parameters()).grad is not None
