import torch


def cell_mrr(target_counts, pred_counts, return_ranks=False):
    """
    Cell-level Mean Reciprocal Rank.

    For each cell i, computes the L2 distance (in log1p space) between
    cell i's true target counts and every cell j's predicted counts.
    The true cell (j == i) should be the closest match; MRR measures
    how often that holds.

    A model that only learns gene-level averages (identical predictions
    for every cell) will score ~2/B, while a perfect cell-specific
    model will score 1.0.

    Args:
        target_counts: (B, N) raw observed counts
        pred_counts:   (B, N) predicted counts (e.g. nbc_hat.mean)

    Returns:
        mrr: scalar tensor, mean reciprocal rank across cells in the batch
    """
    with torch.no_grad():
        x = torch.log1p(target_counts.float())   # (B, N)
        y = torch.log1p(pred_counts.float())      # (B, N)

        # ||x_i - y_j||^2 = ||x_i||^2 + ||y_j||^2 - 2 * x_i · y_j
        x_sq = (x ** 2).sum(dim=1)               # (B,)
        y_sq = (y ** 2).sum(dim=1)               # (B,)
        xy = x @ y.T                              # (B, B)

        dist = x_sq.unsqueeze(1) + y_sq.unsqueeze(0) - 2 * xy  # (B, B)

        diag = dist.diag()                        # (B,)
        ranks = (dist < diag.unsqueeze(1)).sum(dim=1) + 1  # 1-indexed

        if return_ranks:
            return (1.0 / ranks.float()).mean(), ranks
        else:
            return (1.0 / ranks.float()).mean()
