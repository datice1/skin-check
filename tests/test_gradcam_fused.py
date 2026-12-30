"""gradcam_fused must reflect the DINO branch too, not only TinyCNN's last layer.

Uses a stub backbone with DINOv2's token layout (CLS + registers + patch grid) so it
runs without pulling the real DINOv2 from torch.hub.
"""

import threading

import numpy as np
import torch
import torch.nn as nn

from lumen.model_meta import (
    DINO_DIM, META_DIM, Classifier, FusedMetaModel, MetaMLP, TinyCNN, VisionProj, gradcam_fused,
)


class StubDino(nn.Module):
    """Bias-free, so patches of a blank image region stay exactly zero at every block."""

    num_register_tokens = 4

    def __init__(self, patch=14, depth=3):
        super().__init__()
        self.embed = nn.Conv2d(3, DINO_DIM, patch, stride=patch, bias=False)
        self.prefix = nn.Parameter(torch.randn(1, 1 + self.num_register_tokens, DINO_DIM))
        self.blocks = nn.ModuleList(nn.Linear(DINO_DIM, DINO_DIM, bias=False) for _ in range(depth))

    def forward(self, x):
        tokens = self.embed(x).flatten(2).transpose(1, 2)
        tokens = torch.cat([self.prefix.expand(len(x), -1, -1), tokens], dim=1)
        for blk in self.blocks:
            tokens = tokens + torch.tanh(blk(tokens))
        return tokens.mean(1)


def test_gradcam_fused_follows_the_dino_branch():
    torch.manual_seed(0)
    model = FusedMetaModel(StubDino(), TinyCNN(), VisionProj(), MetaMLP(), Classifier()).eval()
    with torch.no_grad():
        model.vision_proj.net[0].weight[:, DINO_DIM:] = 0  # silence the TinyCNN branch

    img = torch.zeros(1, 3, 112, 112)
    img[..., :56, 56:] = torch.randn(1, 3, 56, 56)  # signal only in the top-right quadrant
    cam = gradcam_fused(model, img, torch.zeros(1, META_DIM), out_size=64)

    assert cam.shape == (64, 64)
    assert cam.min() >= 0 and cam.max() > 0.99
    row, col = np.unravel_index(cam.argmax(), cam.shape)
    assert row < 32 and col >= 32  # token grid mapped back in the right orientation

    layers = list(model.cnn.features) + list(model.dino.blocks)
    assert not any(m._forward_hooks or m._forward_pre_hooks for m in layers)


def test_gradcam_fused_is_isolated_from_concurrent_requests():
    """Another thread's forward pass through the shared model, landing mid-heatmap,
    must neither fail nor leak into this heatmap, and no .grad is left on the model."""
    torch.manual_seed(0)
    model = FusedMetaModel(StubDino(), TinyCNN(), VisionProj(), MetaMLP(), Classifier()).eval()
    img, meta = torch.randn(1, 3, 112, 112), torch.zeros(1, META_DIM)
    expected = gradcam_fused(model, img, meta, out_size=64)

    errors = []

    def other_request():
        try:
            with torch.no_grad():
                model(torch.randn(1, 3, 112, 112), meta)
        except Exception as exc:  # noqa: BLE001 - surfaced through the assert below
            errors.append(exc)

    def intrude(_module, _inp):  # fires while gradcam_fused's hooks are registered
        if threading.current_thread() is threading.main_thread():
            other = threading.Thread(target=other_request)
            other.start()
            other.join()

    handle = model.dino.blocks[0].register_forward_pre_hook(intrude)
    try:
        cam = gradcam_fused(model, img, meta, out_size=64)
    finally:
        handle.remove()

    assert not errors
    np.testing.assert_allclose(cam, expected, atol=1e-6)
    assert all(p.grad is None for p in model.parameters())
