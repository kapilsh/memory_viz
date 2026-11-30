"""Record a large snapshot from a real training run, for performance work.

A small GPT-style model trains with AdamW under torch's default recording
settings (Python and C++ stacks) until the trace holds about ENTRIES events.
The files are big (~147 MB per million events) and are not checked in.

    python scripts/make_big_snapshot.py big-1m.pickle 1000000
    node scripts/bench.mjs big-1m.pickle

Needs a CUDA GPU; about 20 s per million events on an RTX 4090.
"""

import sys

import torch
import torch.nn as nn

D, LAYERS, SEQ, BATCH, VOCAB = 512, 8, 256, 16, 8192


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.ln1 = nn.LayerNorm(D)
        self.att = nn.MultiheadAttention(D, 8, batch_first=True)
        self.ln2 = nn.LayerNorm(D)
        self.mlp = nn.Sequential(nn.Linear(D, 4 * D), nn.GELU(), nn.Linear(4 * D, D))

    def forward(self, x):
        h = self.ln1(x)
        x = x + self.att(h, h, h, need_weights=False)[0]
        return x + self.mlp(self.ln2(x))


class GPT(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(VOCAB, D)
        self.blocks = nn.ModuleList(Block() for _ in range(LAYERS))
        self.head = nn.Linear(D, VOCAB)

    def forward(self, t):
        x = self.emb(t)
        for b in self.blocks:
            x = b(x)
        return self.head(x)


def main(out, entries):
    torch.manual_seed(0)
    model = GPT().cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)

    def step():
        t = torch.randint(0, VOCAB, (BATCH, SEQ), device="cuda")
        loss = nn.functional.cross_entropy(model(t).flatten(0, 1), t.flatten())
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)

    torch.cuda.memory._record_memory_history(max_entries=entries)
    # Measure events per step, then run just enough steps to fill the buffer.
    for _ in range(10):
        step()
    per_step = len(torch.cuda.memory._snapshot()["device_traces"][0]) / 10
    steps = int(entries / per_step * 1.05)
    for _ in range(steps):
        step()
    torch.cuda.memory._dump_snapshot(out)
    torch.cuda.memory._record_memory_history(enabled=None)
    print(f"wrote {out}: {10 + steps} steps, ~{per_step:.0f} events per step")


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 1_000_000)
