from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class TransformerBlock(nn.Module):
    def __init__(self, dim: int, heads: int, feedforward_dim: int, dropout: float, attention_dropout: float):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, dropout=attention_dropout, batch_first=True)
        self.drop1 = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, feedforward_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(feedforward_dim, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n = self.norm1(x)
        a, _ = self.attn(n, n, n, need_weights=False)
        x = x + self.drop1(a)
        x = x + self.ffn(self.norm2(x))
        return x


class DPEDIRVisionTransformer(nn.Module):
    """Vision Transformer for privatized VLI, TZCPB, and Huffman-frequency tokens."""

    def __init__(
        self,
        embedding_dim: int = 256,
        num_layers: int = 6,
        num_heads: int = 8,
        feedforward_dim: int = 1024,
        dropout: float = 0.10,
        attention_dropout: float = 0.10,
        max_blocks: int = 1024,
    ):
        super().__init__()
        self.embedding_dim = int(embedding_dim)
        self.max_blocks = int(max_blocks)
        self.vli_proj = nn.Linear(128, embedding_dim)
        self.tzcpb_proj = nn.Linear(3, embedding_dim)
        self.huffman_proj = nn.Sequential(
            nn.Linear(522, embedding_dim * 2),
            nn.LayerNorm(embedding_dim * 2),
            nn.GELU(),
            nn.Linear(embedding_dim * 2, embedding_dim),
        )
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embedding_dim))
        self.position_embedding = nn.Parameter(torch.zeros(1, max_blocks + 2, embedding_dim))
        self.pos_dropout = nn.Dropout(dropout)
        self.blocks = nn.ModuleList([
            TransformerBlock(embedding_dim, num_heads, feedforward_dim, dropout, attention_dropout)
            for _ in range(num_layers)
        ])
        self.final_norm = nn.LayerNorm(embedding_dim)
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.position_embedding, std=0.02)

    def forward(self, vli: torch.Tensor, tzcpb: torch.Tensor, huffman: torch.Tensor) -> torch.Tensor:
        if vli.ndim != 3 or vli.shape[-1] != 128:
            raise ValueError(f'vli must have shape [B, blocks, 128], got {tuple(vli.shape)}')
        if tzcpb.ndim != 3 or tzcpb.shape[-1] != 3:
            raise ValueError(f'tzcpb must have shape [B, blocks, 3], got {tuple(tzcpb.shape)}')
        if huffman.ndim != 2 or huffman.shape[-1] != 522:
            raise ValueError(f'huffman must have shape [B, 522], got {tuple(huffman.shape)}')
        b, blocks, _ = vli.shape
        if blocks > self.max_blocks:
            raise ValueError(f'Input has {blocks} blocks but max_blocks={self.max_blocks}.')

        local_tokens = self.vli_proj(vli) + self.tzcpb_proj(tzcpb)
        global_token = self.huffman_proj(huffman).unsqueeze(1)
        cls = self.cls_token.expand(b, -1, -1)
        x = torch.cat([cls, global_token, local_tokens], dim=1)
        x = x + self.position_embedding[:, :x.shape[1]]
        x = self.pos_dropout(x)
        for block in self.blocks:
            x = block(x)
        embedding = self.final_norm(x[:, 0])
        return F.normalize(embedding, p=2, dim=1)


class DPEDIRRetrievalModel(nn.Module):
    def __init__(self, num_classes: int, **backbone_kwargs):
        super().__init__()
        self.backbone = DPEDIRVisionTransformer(**backbone_kwargs)
        self.classifier = nn.Linear(self.backbone.embedding_dim, int(num_classes))

    def encode(self, vli, tzcpb, huffman):
        return self.backbone(vli, tzcpb, huffman)

    def forward(self, vli, tzcpb, huffman):
        z = self.encode(vli, tzcpb, huffman)
        return z, self.classifier(z)
