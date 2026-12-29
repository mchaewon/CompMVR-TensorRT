"""
export_attention.py

Attention processor for ONNX export of the diffusers 0.25 UNet / VAE.

diffusers' default AttnProcessor computes the attention scores with
    torch.baddbmm(torch.empty(B*heads, Nq, Nk), Q, K^T, beta=0, alpha=scale)
The empty tensor only fills the `input` slot of baddbmm (beta=0 ignores it). With fixed
input shapes the ONNX exporter stores it as a constant of the full attention-matrix size
(512x512, 4 views: [20, 4096, 4096] = 1.25 GiB per layer, 7.8 GiB in the UNet), and the
extra (constant * 0 + ...) between the two matmuls hides the attention pattern from TensorRT.

MatmulAttnProcessor is AttnProcessor (diffusers 0.25.0) line for line, except that the scores
are computed as  softmax(Q K^T * scale [+ mask])  without baddbmm. Same math; the exported
graph is MatMul -> Mul -> Softmax -> MatMul with no large constants.
"""

import torch
from diffusers.utils import USE_PEFT_BACKEND


def matmul_attention_scores(attn, query, key, attention_mask=None):
    """Attention.get_attention_scores without baddbmm (beta=1 with a mask == adding the mask)."""
    dtype = query.dtype
    if attn.upcast_attention:
        query = query.float()
        key = key.float()

    attention_scores = torch.matmul(query, key.transpose(-1, -2)) * attn.scale
    if attention_mask is not None:
        attention_scores = attention_scores + attention_mask

    if attn.upcast_softmax:
        attention_scores = attention_scores.float()

    attention_probs = attention_scores.softmax(dim=-1)
    return attention_probs.to(dtype)


class MatmulAttnProcessor:
    """diffusers 0.25.0 AttnProcessor with matmul_attention_scores in place of baddbmm."""

    def __call__(self, attn, hidden_states, encoder_hidden_states=None, attention_mask=None,
                 temb=None, scale: float = 1.0):
        residual = hidden_states

        args = () if USE_PEFT_BACKEND else (scale,)

        if attn.spatial_norm is not None:
            hidden_states = attn.spatial_norm(hidden_states, temb)

        input_ndim = hidden_states.ndim

        if input_ndim == 4:
            batch_size, channel, height, width = hidden_states.shape
            hidden_states = hidden_states.view(batch_size, channel, height * width).transpose(1, 2)

        batch_size, sequence_length, _ = (
            hidden_states.shape if encoder_hidden_states is None else encoder_hidden_states.shape
        )
        attention_mask = attn.prepare_attention_mask(attention_mask, sequence_length, batch_size)

        if attn.group_norm is not None:
            hidden_states = attn.group_norm(hidden_states.transpose(1, 2)).transpose(1, 2)

        query = attn.to_q(hidden_states, *args)

        if encoder_hidden_states is None:
            encoder_hidden_states = hidden_states
        elif attn.norm_cross:
            encoder_hidden_states = attn.norm_encoder_hidden_states(encoder_hidden_states)

        key = attn.to_k(encoder_hidden_states, *args)
        value = attn.to_v(encoder_hidden_states, *args)

        query = attn.head_to_batch_dim(query)
        key = attn.head_to_batch_dim(key)
        value = attn.head_to_batch_dim(value)

        attention_probs = matmul_attention_scores(attn, query, key, attention_mask)
        hidden_states = torch.bmm(attention_probs, value)
        hidden_states = attn.batch_to_head_dim(hidden_states)

        # linear proj
        hidden_states = attn.to_out[0](hidden_states, *args)
        # dropout
        hidden_states = attn.to_out[1](hidden_states)

        if input_ndim == 4:
            hidden_states = hidden_states.transpose(-1, -2).reshape(batch_size, channel, height, width)

        if attn.residual_connection:
            hidden_states = hidden_states + residual

        hidden_states = hidden_states / attn.rescale_output_factor

        return hidden_states
