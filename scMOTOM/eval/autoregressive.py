"""
scGPT-style autoregressive decoding: shuffle gene order, split into K chunks,
predict each chunk conditioned on prior chunks (via count + gene tokens).
"""

from __future__ import annotations

from typing import Literal

import torch
from torch import Tensor

from scMOTOM.PerceiverIO import PerceiverIO

Method = Literal["sample", "mean"]


def autoregressive_inferer(
    model: PerceiverIO,
    n_genes: int,
    n_groups: int,
    *,
    generator: torch.Generator | None = None,
):
    """
    Build ``infer(batch_ixs, cond_ixs, cap_eff, method='sample')`` for a fixed
    gene panel size and number of autoregressive steps.

    Each call to ``infer`` draws a fresh random gene order (unless ``generator``
    is fixed), splits indices into ``n_groups`` contiguous blocks in that order,
    and fills predicted counts stepwise.

    Args:
        model: trained ``PerceiverIO`` (caller should set ``eval()`` / ``no_grad()``).
        n_genes: number of genes in the panel (same as training sequence length).
        n_groups: number of autoregressive blocks (K in scGPT-style masking).
        generator: optional ``torch.Generator`` for reproducible shuffles.

    Returns:
        ``infer`` closure with signature
        ``(batch_ixs, cond_ixs, cap_eff, method='sample') -> Tensor`` of shape
        ``(B, n_genes)`` in original gene index order (vocab id ``g`` at column ``g``).
    """
    if n_genes < 1:
        raise ValueError("n_genes must be >= 1")
    if n_groups < 1:
        raise ValueError("n_groups must be >= 1")

    def infer(
        batch_ixs: Tensor,
        cond_ixs: Tensor,
        cap_eff: Tensor,
        method: Method = "sample",
    ) -> Tensor:
        ''' 
        Args:
            batch_ixs: (B, M) ; batch indices 
            cond_ixs: (B, L) ; condition indices 
            cap_eff: (B,) ; capture efficiency 
            method: (str) ; 'sample' or 'mean'
        Returns:
            (B, n_genes) ; predicted counts in original gene index order (vocab id ``g`` at column ``g``).
        '''
        if method not in ("sample", "mean"):
            raise ValueError("method must be 'sample' or 'mean'")

        device = batch_ixs.device
        B = batch_ixs.shape[0]

        batch_ixs = batch_ixs if batch_ixs.dim() == 2 else batch_ixs.unsqueeze(0).expand(B, -1)
        cond_ixs = cond_ixs if cond_ixs.dim() == 2 else cond_ixs.unsqueeze(0).expand(B, -1)
        cap_eff = cap_eff if cap_eff.dim() == 1 else cap_eff.view(-1)
        if cap_eff.shape[0] == 1 and B > 1:
            cap_eff = cap_eff.expand(B)

        perm = torch.randperm(n_genes, device=device, generator=generator)
        # pred_stream[:, j] is the prediction for shuffled position j (gene perm[j])
        pred_stream = torch.zeros(B, n_genes, device=device, dtype=torch.float32)

        bounds = [round(i * n_genes / n_groups) for i in range(n_groups + 1)]
        starts, ends = bounds[:-1], bounds[1:]

        for start, end in zip(starts, ends, strict=True):
            if start >= end:
                continue

            ctx_counts = pred_stream[:, :start]
            ctx_genes = perm[:start].unsqueeze(0).expand(B, -1)
            target_ixs = perm[start:end].unsqueeze(0).expand(B, -1)

            nbc = model(
                ctx_counts,
                ctx_genes,
                cond_ixs,
                batch_ixs,
                capture_efficiency=cap_eff,
                target_ixs=target_ixs,
            )
            if method == "sample":
                block = nbc.sample(n_samples=1).squeeze(0)
            else:
                block = nbc.mean

            pred_stream[:, start:end] = block

        out = torch.zeros(B, n_genes, device=device, dtype=pred_stream.dtype)
        out.scatter_(1, perm.unsqueeze(0).expand(B, -1), pred_stream)
        return out

    return infer
