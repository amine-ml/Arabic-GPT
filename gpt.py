"""A small GPT, written from scratch following Andrej Karpathy's
"Let's build GPT" lecture: https://github.com/karpathy/ng-video-lecture"""
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from tokenizer import Tokenizer


@dataclass
class GPTConfig:
    vocab_size: int
    block_size: int = 256
    n_embd: int = 384
    n_head: int = 6
    n_layer: int = 6
    dropout: float = 0.2
    tie_weights: bool = False     # same matrix to read and to predict the tokens (useful with many tokens)


class MultiHeadAttention(nn.Module):
    """lot of heads, we love heads

    All the heads are computed together, which is much faster than one by one. For each head,
    scaled_dot_product_attention computes softmax(q @ k.T / sqrt(head_size)) @ v, where the
    causal mask prevents a character from looking at the ones after it.
    """

    def __init__(self, cfg):
        super().__init__()
        self.n_head = cfg.n_head
        self.p = cfg.dropout
        self.key = nn.Linear(cfg.n_embd, cfg.n_embd, bias=False)
        self.query = nn.Linear(cfg.n_embd, cfg.n_embd, bias=False)
        self.value = nn.Linear(cfg.n_embd, cfg.n_embd, bias=False)
        self.proj = nn.Linear(cfg.n_embd, cfg.n_embd)
        self.dropout = nn.Dropout(cfg.dropout)

    def forward(self, x):
        B, T, C = x.shape
        # (B, T, C) -> (B, n_head, T, head_size)
        k, q, v = (f(x).view(B, T, self.n_head, C // self.n_head).transpose(1, 2)
                   for f in (self.key, self.query, self.value))
        out = F.scaled_dot_product_attention(q, k, v, dropout_p=self.p if self.training else 0.0, is_causal=True)
        out = out.transpose(1, 2).reshape(B, T, C)      # put the heads side by side
        return self.dropout(self.proj(out))


class FeedForward(nn.Module):
    """A simple linear layer followed by a non-linearity"""

    def __init__(self, cfg):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(cfg.n_embd, 4 * cfg.n_embd),
            nn.ReLU(),
            nn.Linear(4 * cfg.n_embd, cfg.n_embd),
            nn.Dropout(cfg.dropout),
        )

    def forward(self, x):
        return self.net(x)


class Block(nn.Module):
    """A transformer block: communication (attention) followed by computation"""

    def __init__(self, cfg):
        super().__init__()
        self.sa = MultiHeadAttention(cfg)
        self.ffwd = FeedForward(cfg)
        self.ln1 = nn.LayerNorm(cfg.n_embd)
        self.ln2 = nn.LayerNorm(cfg.n_embd)

    def forward(self, x):
        x = x + self.sa(self.ln1(x))
        x = x + self.ffwd(self.ln2(x))
        return x


class GPTLanguageModel(nn.Module):

    def __init__(self, cfg):
        super().__init__()
        assert cfg.n_embd % cfg.n_head == 0, "n_embd must be divisible by n_head"
        self.cfg = cfg
        self.token_embedding_table = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.position_embedding_table = nn.Embedding(cfg.block_size, cfg.n_embd)
        self.blocks = nn.Sequential(*[Block(cfg) for _ in range(cfg.n_layer)])
        self.ln_f = nn.LayerNorm(cfg.n_embd)
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size)
        if cfg.tie_weights:
            self.lm_head.weight = self.token_embedding_table.weight
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        tok_emb = self.token_embedding_table(idx)                                    # (B, T, n_embd)
        pos_emb = self.position_embedding_table(torch.arange(T, device=idx.device))  # (T, n_embd)
        x = self.ln_f(self.blocks(tok_emb + pos_emb))                                # (B, T, n_embd)
        logits = self.lm_head(x)                                                     # (B, T, vocab_size)
        if targets is None:
            return logits, None
        return logits, F.cross_entropy(logits.view(B * T, -1), targets.view(B * T))

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None):
        for _ in range(max_new_tokens):
            logits, _ = self(idx[:, -self.cfg.block_size:])     # crop to the context window
            logits = logits[:, -1, :] / temperature             # keep only the last position
            if top_k:
                kth = torch.topk(logits, min(top_k, logits.size(-1))).values[:, [-1]]
                logits = logits.masked_fill(logits < kth, float("-inf"))
            probs = F.softmax(logits, dim=-1)
            idx = torch.cat((idx, torch.multinomial(probs, num_samples=1)), dim=1)
        return idx


def load_model(path, device, dropout=None):
    """Load a run folder (best.pt) or a .pt file. Return (model, checkpoint, tokenizer)"""
    path = Path(path)
    ckpt = torch.load(path / "best.pt" if path.is_dir() else path, map_location=device, weights_only=True)
    state = ckpt["model"]
    # the first checkpoints had one set of matrices per head: put them side by side
    for name in [n for n in state if ".heads.0." in n]:
        heads = [state.pop(name.replace(".heads.0.", f".heads.{i}.")) for i in range(ckpt["config"]["n_head"])]
        state[name.replace(".heads.0.", ".")] = torch.cat(heads)
    if dropout is not None:
        ckpt["config"]["dropout"] = dropout
    model = GPTLanguageModel(GPTConfig(**ckpt["config"])).to(device)
    model.load_state_dict(state)
    return model, ckpt, Tokenizer(ckpt["chars"], ckpt.get("merges", ()))
