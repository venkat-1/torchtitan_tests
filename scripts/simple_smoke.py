#!/usr/bin/env python3
"""Tiny TorchTitan Llama3 model smoke test (single process).

What this is:
- A minimal, readable script that exercises TorchTitan's Llama3 model code.
- Runs a single forward/backward step with random tokens.
- Designed for CPU on macOS, but works on GPU if available.

Why it exists:
- Quick sanity check that TorchTitan imports and model code works.
- Small enough to understand without digging into the full trainer stack.

How to run (macOS / conda env used earlier):
  PYTHONPATH=. /Users/venkat/miniconda3/bin/conda run -n torchtitan-py311 \\
    python scripts/simple_smoke.py --device cpu

Common tweaks:
  --batch 4 --seq 32 --layers 2 --dim 256 --heads 4

Notes:
- We disable optional quantization and pipeline imports to avoid triton deps.
"""

import os

import argparse
import time

import torch
import torch.nn.functional as F

# Avoid pulling optional quantization/pipeline deps (e.g., triton) for CPU-only smoke tests.
os.environ.setdefault("TORCHTITAN_DISABLE_QUANT_IMPORT", "1")
os.environ.setdefault("TORCHTITAN_DISABLE_PIPELINE_IMPORT", "1")

from torchtitan.models.llama3.model.args import TransformerModelArgs
from torchtitan.models.llama3.model.model import Transformer


def build_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="TorchTitan minimal smoke test")
    parser.add_argument("--device", default=None, help="cpu or cuda (default: auto)")
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--seq", type=int, default=16)
    parser.add_argument("--vocab", type=int, default=256)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--dim", type=int, default=128)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def main() -> None:
    args = build_args()
    if args.device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = args.device

    torch.manual_seed(args.seed)

    model_args = TransformerModelArgs(
        dim=args.dim,
        n_layers=args.layers,
        n_heads=args.heads,
        n_kv_heads=args.heads,
        vocab_size=args.vocab,
        max_seq_len=args.seq,
    )

    model = Transformer(model_args).to(device)
    model.init_weights(buffer_device=torch.device(device))
    model.train()

    tokens = torch.randint(0, args.vocab, (args.batch, args.seq), device=device)

    start = time.time()
    logits = model(tokens)
    logits = logits[:, :-1, :].contiguous()
    targets = tokens[:, 1:].contiguous()
    loss = F.cross_entropy(logits.view(-1, args.vocab), targets.view(-1))
    loss.backward()
    duration = (time.time() - start) * 1000.0

    print(f"device={device}")
    print(f"logits shape={tuple(logits.shape)}")
    print(f"loss={loss.item():.6f}")
    print(f"step time={duration:.2f} ms")


if __name__ == "__main__":
    main()
