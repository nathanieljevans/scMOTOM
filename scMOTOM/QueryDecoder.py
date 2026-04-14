import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple

# Check if Flash Attention is available (PyTorch 2.0+)
FLASH_ATTENTION_AVAILABLE = hasattr(F, 'scaled_dot_product_attention')

class QueryDecoder(nn.Module):
    """
    Cross-attention decoder: queries (indexed) attend to latents, then a head maps to outputs.
    
    Optimized with Flash Attention (PyTorch 2.0+) for 2-5x speedup.
    Automatically falls back to standard attention on older PyTorch versions.

    Inputs
    ------
    latents : Tensor, shape (B, M, D)
        The latent sequence (e.g., after encoder cross-attn + latent transformer).
    query_indices : LongTensor, shape (B, Q)
        Indices for query embeddings (e.g., gene ids to predict).
    latent_key_padding_mask : Optional[BoolTensor], shape (B, M)
        True at latent positions to ignore (rare; most leave None).

    Returns
    -------
    preds : Tensor, shape (B, Q, out_dim)
    attn_weights : Optional[Tensor], shape (B, Q, M) if return_attn=True

    Notes
    -----
    - Q = num queries (e.g., genes you want predictions for)
    - K,V = latents
    - Pre-norm + residual + small FFN after cross-attn for stability
    - Uses Flash Attention automatically when available (PyTorch 2.0+)
    """

    def __init__(
        self,
        n_queries_vocab: int,   # e.g., n_genes
        d_model: int,
        out_dim: int = 1,
        n_heads: int = 8,
        d_ff: Optional[int] = None,
        dropout: float = 0.0,
        bias: bool = True,
        return_attn: bool = False,
        tie_query_emb: Optional[nn.Embedding] = None,  # optionally share an existing embedding
        use_flash_attn: bool = True,  # Use Flash Attention if available
    ):
        super().__init__()
        self.d_model = d_model
        self.out_dim = out_dim
        self.n_heads = n_heads
        self.return_attn = return_attn
        self.use_flash_attn = use_flash_attn and FLASH_ATTENTION_AVAILABLE
        
        assert d_model % n_heads == 0, f"d_model={d_model} must be divisible by n_heads={n_heads}"
        self.head_dim = d_model // n_heads
        self.scale = self.head_dim ** -0.5

        if d_ff is None:
            d_ff = 4 * d_model

        # Query embeddings (optionally tie to an external embedding)
        self.query_emb = tie_query_emb if tie_query_emb is not None else nn.Embedding(n_queries_vocab, d_model)
        self.query_dropout = nn.Dropout(dropout) 

        if tie_query_emb is not None: 
            self.query_proj = nn.Linear(self.query_emb.weight.shape[1], d_model, bias=bias)
        else:
            self.query_proj = nn.Identity()

        # Cross-attention: queries -> latents
        self.ln_q = nn.LayerNorm(self.query_emb.weight.shape[1])
        self.ln_kv = nn.LayerNorm(d_model)
        
        if self.use_flash_attn:
            # Manual projections for Flash Attention
            print(f"✅ QueryDecoder using Flash Attention (PyTorch {torch.__version__})")
            self.q_proj = nn.Linear(d_model, d_model, bias=bias)
            self.k_proj = nn.Linear(d_model, d_model, bias=bias)
            self.v_proj = nn.Linear(d_model, d_model, bias=bias)
            self.out_proj = nn.Linear(d_model, d_model, bias=bias)
        else:
            if not FLASH_ATTENTION_AVAILABLE:
                print(f"⚠️  QueryDecoder: Flash Attention NOT available - PyTorch {torch.__version__} (need 2.0+)")
            else:
                print("⚠️  QueryDecoder: Flash Attention disabled manually")
            # Fallback to standard PyTorch MultiheadAttention
            self.attn = nn.MultiheadAttention(
                embed_dim=d_model,
                num_heads=n_heads,
                dropout=dropout,
                batch_first=True,
                bias=bias,
            )
        
        self.dropout = nn.Dropout(dropout)
        self.attn_dropout = dropout

        # Post-attn FFN
        self.ln_ff = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_ff, bias=bias),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model, bias=bias),
            nn.Dropout(dropout),
        )

        # Prediction head
        self.head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, out_dim, bias=bias),
        )

        #self.apply(self.init_weights)

    def init_weights(self, module):
        if isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.Linear):
            torch.nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                torch.nn.init.constant_(module.bias, 0.0)
        elif isinstance(module, nn.LayerNorm):
            torch.nn.init.constant_(module.weight, 1.0)
            torch.nn.init.constant_(module.bias, 0.0)

    def _flash_attention(
        self,
        q: torch.Tensor,  # (B, Q, D)
        k: torch.Tensor,  # (B, M, D)
        v: torch.Tensor,  # (B, M, D)
        key_padding_mask: Optional[torch.Tensor] = None,  # (B, M)
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Flash Attention using F.scaled_dot_product_attention (PyTorch 2.0+).
        Automatically uses Flash Attention 2 on supported hardware.
        """
        B, Q, D = q.shape
        M = k.shape[1]
        
        # Project and reshape: (B, S, D) -> (B, H, S, D_h)
        q = self.q_proj(q).view(B, Q, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(k).view(B, M, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(v).view(B, M, self.n_heads, self.head_dim).transpose(1, 2)
        
        # Prepare attention mask
        attn_mask = None
        if key_padding_mask is not None:
            # SDPA expects True=keep, False=mask, so invert the input mask
            attn_mask = ~key_padding_mask  # (B, M)
        
        # Use Flash Attention via scaled_dot_product_attention
        if not self.return_attn:
            # Most efficient path - no attention weights needed
            out = F.scaled_dot_product_attention(
                q, k, v,
                attn_mask=attn_mask,
                dropout_p=self.attn_dropout if self.training else 0.0,
                is_causal=False,
            )
            attn_weights = None
        else:
            # Manual attention when we need weights
            # (B, H, Q, D_h) @ (B, H, D_h, M) -> (B, H, Q, M)
            attn = torch.matmul(q, k.transpose(-2, -1)) * self.scale
            
            if key_padding_mask is not None:
                # Set masked positions to -inf
                attn = attn.masked_fill(
                    key_padding_mask.view(B, 1, 1, M), float('-inf')
                )
            
            attn = F.softmax(attn, dim=-1)
            if self.training and self.attn_dropout > 0:
                attn = F.dropout(attn, p=self.attn_dropout)
            
            # Average attention weights across heads for output
            attn_weights = attn.mean(dim=1)  # (B, Q, M)
            
            # Apply attention to values
            out = torch.matmul(attn, v)  # (B, H, Q, D_h)
        
        # Reshape back: (B, H, Q, D_h) -> (B, Q, H, D_h) -> (B, Q, D)
        out = out.transpose(1, 2).contiguous().view(B, Q, D)
        out = self.out_proj(out)
        
        return out, attn_weights

    def forward(
        self,
        latents: torch.Tensor,                       # (B, M, D)
        query_indices: torch.Tensor,                 # (B, Q)
        latent_key_padding_mask: Optional[torch.Tensor] = None,  # (B, M) True=ignore
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        B, M, D = latents.shape
        assert D == self.d_model, f"D mismatch: latents have {D}, expected {self.d_model}"

        # Build query embeddings
        q = self.query_dropout(self.query_emb(query_indices))            # (B, Q, D)

        # Pre-norm
        qn  = self.ln_q(q)
        qn = self.query_proj(qn)
        kvn = self.ln_kv(latents)

        # Cross-attention: Q (queries) attends to K,V (latents)
        if self.use_flash_attn:
            dec, attn_w = self._flash_attention(
                qn, kvn, kvn,
                key_padding_mask=latent_key_padding_mask
            )
        else:
            # Standard attention fallback
            dec, attn_w = self.attn(
                qn, kvn, kvn,
                key_padding_mask=latent_key_padding_mask,
                need_weights=self.return_attn,
                average_attn_weights=True,
            )

        # Residual + FFN
        dec = q + self.dropout(dec)
        dec = dec + self.ff(self.ln_ff(dec))         # (B, Q, D)

        # Predictions
        preds = self.head(dec)                       # (B, Q, out_dim)

        if self.return_attn:
            return preds, attn_w
        else:
            return preds, None