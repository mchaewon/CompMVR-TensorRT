"""
opt_patches.py

Inference-time optimizations for CompMVR that need no retraining and leave the original
code (diffusion/CompMVR.py, cpe/cpe.py) untouched. Each one can be switched on and off at
runtime, so the same loaded model can be measured / compared with and without it.

  set_sdpa_view_attention(True)
      ViewConsistency3DAttention.forward computes softmax(QK^T * scale) V with two matmuls,
      which materializes the full (V*HW) x (V*HW) attention matrix per head
      (512x512 input, 4 views: 16384 x 16384 x 5 heads in the largest UNet blocks).
      The patched forward computes the same thing with F.scaled_dot_product_attention,
      which dispatches to the flash / memory-efficient kernels and never stores that matrix.
      Same weights, same math; outputs differ only by floating-point rounding.

  cpe_embed(comp, lq01, fp16=True)
      The CPE (stage 1) runs in fp32 even when --mixed_precision fp16 is used, because
      scripts/inference.py never casts it. This runs it under torch.autocast(fp16) and returns
      the embedding as fp32, so everything after it (proj, UNet) is unchanged.
"""

import torch
import torch.nn.functional as F

from diffusion.CompMVR import ViewConsistency3DAttention

_ORIGINAL_VIEW_ATTN_FORWARD = ViewConsistency3DAttention.forward


def _sdpa_view_attn_forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
    """Same computation as ViewConsistency3DAttention.forward, attention via SDPA."""
    B_V, HW, C = hidden_states.shape
    V = self.num_views
    B = B_V // V

    x = self.norm(hidden_states).reshape(B, V * HW, C)

    def split_heads(t):
        return t.reshape(B, V * HW, self.num_heads, self.head_dim).transpose(1, 2)

    q = split_heads(self.to_q(x))
    k = split_heads(self.to_k(x))
    v = split_heads(self.to_v(x))

    # SDPA's default scale is 1/sqrt(q.shape[-1]) = head_dim ** -0.5 = self.scale
    # (torch 2.0 has no `scale` argument, so this relies on the default being equal).
    out = F.scaled_dot_product_attention(q, k, v)

    out = out.transpose(1, 2).reshape(B, V * HW, self.inner_dim)
    out = self.to_out(out).reshape(B_V, HW, C)
    return hidden_states + out


def set_sdpa_view_attention(enabled: bool) -> None:
    """Patch (or restore) ViewConsistency3DAttention.forward for every instance."""
    ViewConsistency3DAttention.forward = (
        _sdpa_view_attn_forward if enabled else _ORIGINAL_VIEW_ATTN_FORWARD)


def sdpa_view_attention_enabled() -> bool:
    return ViewConsistency3DAttention.forward is _sdpa_view_attn_forward


@torch.no_grad()
def cpe_embed(comp, lq01: torch.Tensor, fp16: bool = False) -> torch.Tensor:
    """comp.get_visual_embedding(lq01), optionally under fp16 autocast. Always returns fp32."""
    if not fp16:
        return comp.get_visual_embedding(lq01)
    with torch.autocast(device_type="cuda", dtype=torch.float16):
        emb = comp.get_visual_embedding(lq01)
    return emb.float()
