import torch
import torch.nn as nn
import torch.nn.functional as F
from scMOTOM.CrossAttentionLatents import CrossAttentionLatents
from scMOTOM.MLP import MLP
from scMOTOM.QueryDecoder import QueryDecoder
from scMOTOM.NBCapture import NBCapture


class PerceiverIO(torch.nn.Module):
    def __init__(self, gene_vocab, cond_vocab, batch_vocab, 
                    d_model, n_latents, 
                    n_layers, n_heads, d_ff, dropout, 
                    expr_bins=20, max_expr=10): 
        super().__init__()
        
        self.d_model = d_model
        self.n_latents = n_latents
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.d_ff = d_ff
        self.dropout = dropout
        self.expr_bins = expr_bins
        self.max_expr = max_expr
        self.gene_vocab = gene_vocab
        self.cond_vocab = cond_vocab
        self.batch_vocab = batch_vocab

        self.expr_embed = torch.nn.Embedding(expr_bins + 1, d_model)
        self.gene_embed = torch.nn.Embedding(len(gene_vocab), d_model)
        self.cond_embed = torch.nn.Embedding(len(cond_vocab), d_model)
        self.batch_embed = torch.nn.Embedding(len(batch_vocab), d_model)

        # initialize embeddings
        torch.nn.init.normal_(self.expr_embed.weight, mean=0.0, std=0.02)
        torch.nn.init.normal_(self.gene_embed.weight, mean=0.0, std=0.02)
        torch.nn.init.normal_(self.cond_embed.weight, mean=0.0, std=0.02)
        torch.nn.init.normal_(self.batch_embed.weight, mean=0.0, std=0.02)

        self.prenorm = nn.LayerNorm(d_model)

        # cross-attention layer to attend to the latent sequence
        self.cal = CrossAttentionLatents(d_model=d_model, 
                                            n_latents=n_latents, 
                                            n_heads=n_heads, 
                                            d_ff=d_ff, 
                                            dropout=dropout, 
                                            return_attn=False) 

        self.enc = nn.TransformerEncoder(
                        encoder_layer=nn.TransformerEncoderLayer(
                                    d_model=d_model,
                                    nhead=n_heads,
                                    dim_feedforward=d_ff,
                                    dropout=dropout,
                                    activation="gelu",
                                    batch_first=True,
                                    )
                        , num_layers=n_layers)

        self.qd = QueryDecoder(n_queries_vocab=len(gene_vocab), 
                                        d_model=d_model, 
                                        out_dim=2, 
                                        n_heads=n_heads, 
                                        d_ff=d_ff, 
                                        dropout=dropout, 
                                        return_attn=False, 
                                        tie_query_emb=None)

    def embed_counts(self, counts):
        '''
        Args:
            counts_ixs: (B, N) ; binned expression indices
        Returns:
            counts: (B, N, d_model) ; binned expression embeddings
        '''
        counts = torch.log1p(counts)
        counts_ixs = torch.bucketize(counts, torch.linspace(0, self.max_expr, self.expr_bins, device=counts.device))
        counts = self.expr_embed(counts_ixs) # shape: (B, N, d_model)
        return counts


    def forward(self, counts, gene_ixs, cond_ixs, batch_ixs, capture_efficiency=None, target_ixs=None): 
        ''' 
        Args:
            counts: (B, N) ; counts data  
            gene_ixs: (B, N) ; gene indices
            cond_ixs: (B, L) ; condition indices
            batch_ixs: (B, M) ; batch indices 
            capture_efficiency: (B,) ; capture efficiency
            target_ixs: (B, N) ; target gene indices ; the genes that should be predicted ; if None, gene_ixs will be used
        Returns:
            NBCapture: (B, N) ; negative binomial capture ; shape: (B, gene_ixs.shape[1]) or (B, target_ixs.shape[1])
        ''' 
        B = counts.shape[0]
        N = counts.shape[1]
        L = cond_ixs.shape[1]
        M = batch_ixs.shape[1] 

        target_ixs = gene_ixs if target_ixs is None else target_ixs # shape: (B, N_out)
        N_out = target_ixs.shape[1]

        # allow for no gene or count input (autoregressive inference)
        if (gene_ixs is None) & (counts is None):   
            z_gene = 0 
        else: 
            z_gene = self.gene_embed(gene_ixs) + self.embed_counts(counts) # shape: (B, N, d_model)

        z_cond = self.cond_embed(cond_ixs) # shape: (B, L, d_model)
        z_batch = self.batch_embed(batch_ixs) # shape: (B, M, d_model)

        z = torch.cat([z_gene, z_cond, z_batch], dim=1) # shape: (B, N + L + M, d_model)

        self.prenorm(z)

        z, _ = self.cal(z) # shape: (B, n_latents, d_model)
        z = self.enc(z) # shape: (B, n_latents, d_model)
        z, _ = self.qd(z, target_ixs) # shape: (B, N_out, 2) 

        mu = F.softplus(z[..., 0])        # (B, N_out), positive
        logvar = z[..., 1]                  # (B, N_out), unconstrained

        return NBCapture(mu, logvar, capture_efficiency) # shape: (B, N_out)