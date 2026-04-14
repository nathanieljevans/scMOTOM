import torch 

class scDataset(torch.utils.data.Dataset):
    def __init__(self, adata, gene_vocab, cond_vocab, batch_vocab, 
                        batch_columns, cond_columns, 
                        gene_column, capture_efficiency_column,
                        shuffle_genes=False):

        self.adata = adata
        self.gene_vocab = gene_vocab
        self.cond_vocab = cond_vocab
        self.batch_vocab = batch_vocab
        self.batch_columns = batch_columns
        self.cond_columns = cond_columns
        self.gene_column = gene_column
        self.capture_efficiency_column = capture_efficiency_column
        self.shuffle_genes = shuffle_genes

        gene2ix = {gene: i for i, gene in enumerate(gene_vocab)}
        cond2ix = {cond: i for i, cond in enumerate(cond_vocab)}
        batch2ix = {batch: i for i, batch in enumerate(batch_vocab)} 

        self.adata.var = self.adata.var.assign( **{'gene_ix': self.adata.var[gene_column].astype(str).map(gene2ix).astype('int64').values})
        for i, cond_column in enumerate(cond_columns):
            self.adata.obs = self.adata.obs.assign( **{f'cond_ix_{i}': self.adata.obs[cond_column].astype(str).map(cond2ix).astype('int64').values})
        for i, batch_column in enumerate(batch_columns):
            self.adata.obs = self.adata.obs.assign( **{f'batch_ix_{i}': self.adata.obs[batch_column].astype(str).map(batch2ix).astype('int64').values})

    def __len__(self):
        return len(self.adata)

    def __getitem__(self, idx):
        row = self.adata[idx]

        X = torch.tensor(row.X.toarray().squeeze(0), dtype=torch.long)
        gene_ix = torch.tensor(row.var['gene_ix'].values, dtype=torch.long)
        cond_ix = torch.tensor([row.obs[f'cond_ix_{i}'].values[0] for i in range(len(self.cond_columns))], dtype=torch.long)
        batch_ix = torch.tensor([row.obs[f'batch_ix_{i}'].values[0] for i in range(len(self.batch_columns))], dtype=torch.long)
        capture_efficiency = torch.tensor(row.obs[self.capture_efficiency_column].values[0], dtype=torch.float32)

        if self.shuffle_genes:
            ixs = torch.randperm(len(gene_ix))
            X = X[ixs]
            gene_ix = gene_ix[ixs]

        return X, gene_ix, cond_ix, batch_ix, capture_efficiency