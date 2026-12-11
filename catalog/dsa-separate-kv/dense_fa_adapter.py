"""CANN 9.1 dense attention with the public separate-K/V DSA contract."""

from functools import partial

PROVIDERS = ("cann-sdpa", "cann-fia", "cann-fas")
SCALE = 0.0625


def dense_fa_entry(provider, torch_npu):
    if provider not in PROVIDERS:
        raise ValueError(f"Unknown dense attention provider: {provider}")
    return partial(_run, provider, torch_npu)


def _run(provider, torch_npu, q, k, v, indices, attention_mask):
    import torch
    from torch.nn import functional as F

    positions = indices.unsqueeze(1).long()
    selected_keep = attention_mask.gather(-1, positions)
    keep = torch.zeros_like(attention_mask).scatter_(-1, positions, selected_keep)
    empty = ~selected_keep.any(dim=-1, keepdim=True)

    if provider == "cann-sdpa":
        out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=keep, dropout_p=0.0, is_causal=False, scale=SCALE
        )
    else:
        args = dict(
            atten_mask=~keep,
            input_layout="BNSD",
            scale=SCALE,
            sparse_mode=1,
            inner_precise=2,
        )
        heads = q.shape[1]
        if provider == "cann-fia":
            out = torch_npu.npu_fused_infer_attention_score(
                q, k, v, num_heads=heads, num_key_value_heads=k.shape[1], **args
            )[0]
        else:
            out = torch_npu.npu_fusion_attention(
                q, k, v, head_num=heads, keep_prob=1.0, **args
            )[0]

    result = out.transpose(1, 2).contiguous()
    return result.masked_fill_(empty.transpose(1, 2), 0)
