#!/usr/bin/env python3
"""Micro-example: TorchTitan ParallelDims on CPU with 2 ranks.

What this is:
- A minimal script that constructs TorchTitan's ParallelDims and builds meshes.
- Prints mesh sizes for dp/tp/pp/cp + batch/loss from rank 0.

Why it exists:
- Lets you see TorchTitan's mesh bookkeeping without running training.
- Useful for checking that your parallelism degrees match WORLD_SIZE.

How to run (2 CPU ranks):
  PYTHONPATH=. /Users/venkat/miniconda3/bin/conda run -n torchtitan-py311 \\
    torchrun --nproc_per_node=2 scripts/parallel_dims_micro.py

Try different degrees (must multiply to world size):
  --dp 2 --tp 1 --pp 1 --cp 1
  --dp 1 --tp 2 --pp 1 --cp 1
"""

import os
import argparse

import torch.distributed as dist

# Avoid optional deps in lightweight CPU environments.
os.environ.setdefault("TORCHTITAN_DISABLE_QUANT_IMPORT", "1")
os.environ.setdefault("TORCHTITAN_DISABLE_PIPELINE_IMPORT", "1")

from torchtitan.distributed.parallel_dims import ParallelDims
import torchtitan.distributed.parallel_dims as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="ParallelDims micro-example")
    parser.add_argument("--backend", default="gloo")
    parser.add_argument("--dp", type=int, default=2)
    parser.add_argument("--tp", type=int, default=1)
    parser.add_argument("--pp", type=int, default=1)
    parser.add_argument("--cp", type=int, default=1)
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    dist.init_process_group(backend=args.backend)
    world_size = dist.get_world_size()
    rank = dist.get_rank()

    # Force CPU mesh for macOS.
    pd.device_type = "cpu"

    dims = ParallelDims(
        dp_replicate=args.dp,
        dp_shard=1,
        cp=args.cp,
        tp=args.tp,
        pp=args.pp,
        ep=1,
        etp=1,
        world_size=world_size,
    )

    dims.build_mesh()

    if rank == 0:
        print(f"world_size={world_size}")
        print("meshes:")
        for name in ["dp_replicate", "tp", "pp", "cp", "batch", "loss"]:
            mesh = dims.get_optional_mesh(name)
            size = mesh.size() if mesh is not None else 1
            print(f"  {name}: size={size}")

    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
