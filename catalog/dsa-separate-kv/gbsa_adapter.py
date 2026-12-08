"""GBSA BNSD adapter for TileOPs DSASeparateKVFwdOp."""

from functools import partial

import torch


def gbsa_entry(ops, q, k):
    """Prepare shape-only descriptors once, as the GBSA API takes device lengths."""
    b, heads, sq, dim = q.shape
    t = k.shape[2]
    lengths = dict(
        seqused_q=torch.full((b,), sq, dtype=torch.int32, device=q.device),
        seqused_kv=torch.full((b,), t, dtype=torch.int32, device=q.device),
        layout_q="BNSD",
        layout_kv="BNSD",
        layout_sparse_pattern=4,
        mask_mode=0,
        quant_mode=0,
        softmax_precision=1,
        residual_block_mode=0,
        is_consistent_topk=False,
    )
    return partial(_run, ops, heads, dim, sq, t, lengths)


def _run(ops, heads, dim, sq, t, lengths, q, k, v, indices, attention_mask):
    """Fold the shared keep mask into GBSA's sorted per-head selected positions."""
    ksel = indices.shape[-1]
    sorted_ids = indices.long().sort(dim=-1).values
    keep = attention_mask.squeeze(1).gather(2, sorted_ids)
    counts = keep.sum(dim=-1, dtype=torch.int32)
    packed = torch.where(keep, sorted_ids, t).sort(dim=-1).values
    slots = torch.arange(ksel, device=indices.device)
    packed = torch.where(slots < counts.unsqueeze(-1), packed, -1)
    sparse_ids = (
        packed.to(torch.int32).reshape(-1, ksel).expand(heads, -1, -1).contiguous()
    )
    sparse_counts = counts.reshape(1, -1).expand(heads, -1).contiguous()

    block_shape = [1, 1]
    metadata = ops.generic_block_sparse_attention_metadata(
        sparse_ids,
        sparse_counts,
        heads,
        heads,
        dim,
        block_shape,
        max_seqlen_q=sq,
        max_seqlen_kv=t,
        **lengths,
    )
    output, _ = ops.generic_block_sparse_attention(
        q,
        k,
        v,
        sparse_ids,
        sparse_counts,
        block_shape,
        metadata=metadata,
        softmax_scale=0.0625,
        return_softmax_lse=False,
        **lengths,
    )
    output = output.transpose(1, 2).contiguous()
    # The public contract explicitly defines a zero output for empty selections.
    output.masked_fill_(counts.eq(0).unsqueeze(-1).unsqueeze(-1), 0)
    return output
