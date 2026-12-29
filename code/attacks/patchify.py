"""Differentiable round-trip between a [0,1] image and the processor's pixel_values.

The attack budget is defined in pixel space (docs/protocol.md 3), but the model
is fed `pixel_values`, which the Qwen image processor produces by rescaling,
normalising and then rearranging the resized image into patches. Perturbing
`pixel_values` directly would put the budget in the normalised, patch-shuffled
space, which is not the budget the protocol specifies.

This module inverts the rearrangement and the normalisation, so the attack can
run on the resized image in [0,1] and the result can be written back. Both
directions are plain reshapes, permutes and an affine map, so both are exact and
differentiable. `verify_round_trip` checks exactness on real inputs rather than
trusting the layout: the processor's permutation order is an implementation
detail and must be confirmed, not assumed.
"""
from __future__ import annotations

import torch


class PatchLayout:
    """Geometry of one processed image, read from the processor's own config."""

    def __init__(self, processor, grid_thw):
        ip = processor.image_processor
        self.patch = int(getattr(ip, "patch_size", 16))
        self.temporal = int(getattr(ip, "temporal_patch_size", 2))
        self.merge = int(getattr(ip, "merge_size", 2))
        self.channels = 3
        g = [int(x) for x in (grid_thw[0] if grid_thw.dim() == 2 else grid_thw)]
        self.grid_t, self.grid_h, self.grid_w = g
        mean = torch.tensor(ip.image_mean, dtype=torch.float32)
        std = torch.tensor(ip.image_std, dtype=torch.float32)
        self.mean, self.std = mean, std

    @property
    def height(self):
        return self.grid_h * self.patch

    @property
    def width(self):
        return self.grid_w * self.patch

    @property
    def dim(self):
        return self.channels * self.temporal * self.patch * self.patch

    def __repr__(self):
        return (f"PatchLayout(grid={self.grid_t}x{self.grid_h}x{self.grid_w}, "
                f"patch={self.patch}, temporal={self.temporal}, merge={self.merge}, "
                f"image={self.height}x{self.width}, dim={self.dim})")


def _perm_shapes(L: PatchLayout):
    """Shapes and permutation used by the processor, and their inverses."""
    pre = (L.grid_t, L.temporal, L.channels,
           L.grid_h // L.merge, L.merge, L.patch,
           L.grid_w // L.merge, L.merge, L.patch)
    perm = (0, 3, 6, 4, 7, 2, 1, 5, 8)
    inv = tuple(perm.index(i) for i in range(len(perm)))
    return pre, perm, inv


def image_to_pixel_values(x01: torch.Tensor, L: PatchLayout) -> torch.Tensor:
    """(3, H, W) in [0,1] -> (grid_t*grid_h*grid_w, dim), normalised. Differentiable."""
    if x01.shape != (L.channels, L.height, L.width):
        raise ValueError(f"expected {(L.channels, L.height, L.width)}, got {tuple(x01.shape)}")
    mean = L.mean.to(x01.device, x01.dtype).view(-1, 1, 1)
    std = L.std.to(x01.device, x01.dtype).view(-1, 1, 1)
    norm = (x01 - mean) / std
    # the processor repeats the single frame temporal_patch_size times
    frames = norm.unsqueeze(0).expand(L.temporal, -1, -1, -1)          # (T, C, H, W)
    pre, perm, _ = _perm_shapes(L)
    p = frames.reshape(pre)
    p = p.permute(perm)
    return p.reshape(L.grid_t * L.grid_h * L.grid_w, L.dim)


def pixel_values_to_image(pv: torch.Tensor, L: PatchLayout) -> torch.Tensor:
    """Inverse of the above; returns (3, H, W) in [0,1] (the first temporal frame)."""
    pre, perm, inv = _perm_shapes(L)
    permuted = tuple(pre[i] for i in perm)
    p = pv.reshape(permuted).permute(inv).reshape(L.temporal, L.channels, L.height, L.width)
    norm = p[0]
    mean = L.mean.to(pv.device, pv.dtype).view(-1, 1, 1)
    std = L.std.to(pv.device, pv.dtype).view(-1, 1, 1)
    return norm * std + mean


def verify_round_trip(pv: torch.Tensor, L: PatchLayout, tol: float = 2e-3):
    """Confirm the layout on a real pixel_values tensor.

    Returns (ok, detail). Checks that recovering the image and re-encoding it
    reproduces pv, that the recovered image lies in [0,1], and that the two
    temporal copies are identical (they must be, for a still image).
    """
    pv32 = pv.detach().float()
    img = pixel_values_to_image(pv32, L)
    back = image_to_pixel_values(img.clamp(0, 1), L)
    max_err = float((back - pv32).abs().max())
    lo, hi = float(img.min()), float(img.max())
    pre, perm, inv = _perm_shapes(L)
    permuted = tuple(pre[i] for i in perm)
    frames = pv32.reshape(permuted).permute(inv).reshape(L.temporal, L.channels, L.height, L.width)
    frame_err = float((frames[0] - frames[1]).abs().max()) if L.temporal > 1 else 0.0
    ok = max_err <= tol and -0.01 <= lo and hi <= 1.01 and frame_err <= 1e-5
    return ok, dict(max_reencode_err=max_err, image_min=lo, image_max=hi,
                    temporal_frame_diff=frame_err, tol=tol)
