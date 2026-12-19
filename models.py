import math, torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence
from corpus import *

torch.set_num_threads(3)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


class Attention(nn.Module):
    """Manual projections, head split, scaled dot product, masks and head merge."""

    def __init__(self, d=64, heads=4):
        super().__init__()
        self.h = heads
        self.q, self.k, self.v, self.merge = [nn.Linear(d, d) for _ in range(4)]

    def forward(self, x, memory, valid, causal=False):
        def split(z):
            return z.reshape(z.size(0), z.size(1), self.h, -1).transpose(1, 2)

        q, k, v = split(self.q(x)), split(self.k(memory)), split(self.v(memory))
        scores = q @ k.transpose(-1, -2) / math.sqrt(k.size(-1))
        allowed = valid[:, None, None, :]
        if causal:
            allowed = allowed & torch.ones_like(scores[0, 0], dtype=torch.bool).tril()
        weights = scores.masked_fill(~allowed, -torch.inf).softmax(-1)
        return self.merge((weights @ v).transpose(1, 2).reshape_as(x))


class Block(nn.Module):
    def __init__(self, decoder=False):
        super().__init__()
        self.att = Attention()
        self.cross = Attention() if decoder else None
        self.ff = nn.Sequential(
            nn.Linear(64, 128), nn.GELU(), nn.Dropout(0.15), nn.Linear(128, 64)
        )
        self.ln = nn.ModuleList(nn.LayerNorm(64) for _ in range(3 if decoder else 2))
        self.drop = nn.Dropout(0.15)

    def forward(self, x, mask, memory=None):
        x = self.ln[0](x + self.drop(self.att(x, x, mask, self.cross is not None)))
        if self.cross is not None:
            x = self.ln[2](x + self.drop(self.cross(x, memory, mask)))
        return self.ln[1](x + self.drop(self.ff(x)))


class Scratch(nn.Module):
    def __init__(self, vocab, chars, normalize=True, use_chars=True):
        super().__init__()
        self.cfg = (vocab, chars, normalize, use_chars)
        self.emb = nn.Embedding(len(vocab) + 2, 64, padding_idx=0)
        self.pos = nn.Embedding(128, 64)
        self.char = nn.Embedding(len(chars) + 2, 24, padding_idx=0)
        self.conv = nn.Conv1d(24, 64, 3, padding=1)
        self.encoder = Block()
        self.decoder = Block(True)
        self.head = nn.Linear(64, 3)
        self.drop = nn.Dropout(0.15)

    def forward(self, rows, t):
        vocab, chars, normalize, use_chars = self.cfg
        words = [[norm(w) if normalize else w for w in r["w"][:128]] for r in rows]
        ids = pad_sequence(
            [torch.tensor([vocab.get(w, 1) for w in row]) for row in words],
            batch_first=True,
        ).to(DEVICE)
        mask = ids.ne(0)
        x = self.emb(ids) + self.pos(torch.arange(ids.size(1), device=DEVICE))
        if use_chars:
            c = [
                [
                    [chars.get(l, 1) for l in w[:20]] + [0] * max(0, 20 - len(w))
                    for w in row
                ]
                + [[0] * 20] * (ids.size(1) - len(row))
                for row in words
            ]
            a = self.char(torch.tensor(c, device=DEVICE)).flatten(0, 1).transpose(1, 2)
            x = x + self.conv(a).relu().amax(-1).reshape_as(x)
        x = self.drop(x)
        memory = self.encoder(x, mask)
        # Aligned decoder queries are source words, never target labels.
        h = self.decoder(x, mask, memory)
        if t:
            return self.head(
                (h * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True)
            )
        return [z[: len(w)] for z, w in zip(self.head(h), words)]


class LowRank(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base = base
        self.down = nn.Linear(768, 8, bias=False)
        self.up = nn.Linear(8, 768, bias=False)
        nn.init.zeros_(self.up.weight)

    def forward(self, x):
        return self.base(x) + 2 * self.up(self.down(x))


class Tuned(nn.Module):
    def __init__(self, last):
        super().__init__()
        self.last = last.requires_grad_(False)
        att = last.attention.self
        att.query = LowRank(att.query)
        att.value = LowRank(att.value)
        last.output.LayerNorm.requires_grad_(True)
        self.heads = nn.ModuleList(
            nn.Sequential(nn.Dropout(0.15), nn.Linear(768, 3)) for _ in range(2)
        )

    def forward(self, rows, t):
        hs, idx = zip(*(r["hidden"] for r in rows))
        x = pad_sequence(hs, batch_first=True).to(DEVICE)
        mask = (
            torch.arange(x.size(1), device=DEVICE)[None, :]
            < torch.tensor(list(map(len, hs)), device=DEVICE)[:, None]
        )
        h = self.last(x, attention_mask=(~mask)[:, None, None, :].float() * -10000.0)[0]
        if t:
            return self.heads[1](
                (h * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True)
            )
        z = self.heads[0](h)
        return [a[b] for a, b in zip(z, idx)]


def last_layer():
    from transformers import BertModel

    return BertModel.from_pretrained(
        BASE, add_pooling_layer=False, attn_implementation="eager"
    ).encoder.layer[-1]
