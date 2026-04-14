import numpy as np

def capture_efficiency(adata, sample_size=10000, n_least_variable_genes=2000):

    # Compute dispersion (variance/mean) for ALL genes manually on raw counts
    # This avoids issues with sc.pp.highly_variable_genes requiring n_top_genes
    if sample_size is not None:
        sample_size = min(sample_size, adata.n_obs)
        ixs = np.random.choice(adata.n_obs, size=sample_size, replace=False)
        X = adata[ixs].X.toarray() if hasattr(adata.X, 'toarray') else adata[ixs].X
    else:
        X = adata.X.toarray() if hasattr(adata.X, 'toarray') else adata.X

    gene_means = np.mean(X, axis=0)
    gene_vars = np.var(X, axis=0)

    # Dispersion = variance / mean (coefficient of variation squared for Poisson-like data)
    epsilon = 1e-10
    dispersion = gene_vars / (gene_means + epsilon)

    adata.var['means'] = gene_means
    adata.var['variances'] = gene_vars
    adata.var['dispersion'] = dispersion

    # Estimate capture efficiency from the LEAST variable genes
    # These approximate stable "housekeeping" genes
    gene_stats = adata.var[['means', 'variances', 'dispersion']].copy()
    gene_stats_sorted = gene_stats.sort_values('dispersion', ascending=True)
    least_variable_genes = gene_stats_sorted.head(n_least_variable_genes).index

    adata_lv = adata[:, least_variable_genes].copy()
    capture_efficiency_raw = np.array(adata_lv.X.mean(axis=1)).flatten()

    # Normalize capture efficiency to [0, 1] range
    max_val = capture_efficiency_raw.max()
    ce = capture_efficiency_raw / max_val if max_val > 0 else capture_efficiency_raw

    adata.obs = adata.obs.assign(capture_efficiency=ce)

    return adata