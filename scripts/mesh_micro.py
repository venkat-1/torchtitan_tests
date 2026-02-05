#!/usr/bin/env python3
"""Micro-example: explicit distributed meshes on CPU (DP/TP-style wiring).

What this is:
- A minimal PyTorch DTensor example (not full TorchTitan training).
- Demonstrates how DeviceMesh + placements map to DP/TP behavior:
  - DP-style: Replicate placement across ranks.
  - TP-style: Shard placement across ranks, then gather back.

Why it exists:
- Builds intuition for how TorchTitan uses meshes under the hood.
- Small enough to run on a laptop with 2 processes.

How to run (2 CPU ranks):
  PYTHONPATH=. /Users/venkat/miniconda3/bin/conda run -n torchtitan-py311 \\
    torchrun --nproc_per_node=2 scripts/mesh_micro.py

Expected output:
- Rank 0 prints the replicated tensor and the sharded-then-gathered tensor.
"""

import os
import argparse

import torch
import torch.distributed as dist
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.tensor import DTensor, Replicate, Shard


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Mesh micro-example")
    parser.add_argument("--backend", default="gloo")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    rank = int(os.environ.get("RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))

    dist.init_process_group(backend=args.backend)

    device = torch.device("cpu")
    mesh = DeviceMesh(device.type, torch.arange(world_size))

    # DP-style: replicate across ranks
    local = torch.full((2, 4), float(rank), device=device)
    dt_repl = DTensor.from_local(local, mesh, placements=[Replicate()])

    # TP-style: shard along dim 0
    dt_shard = DTensor.from_local(local, mesh, placements=[Shard(0)])
    dt_gather = dt_shard.redistribute(mesh, [Replicate()])

    if rank == 0:
        print(f"world_size={world_size}")
        print(f"mesh={mesh}")
        print("replicated local (rank0):")
        print(dt_repl.to_local())
        print("sharded then gathered (rank0):")
        print(dt_gather.to_local())

    dist.destroy_process_group()


if __name__ == "__main__":
    main()
