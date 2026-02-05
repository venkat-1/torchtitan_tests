# TorchTitan Micro-Examples

This folder contains small, focused scripts designed to be easy to run and easy to read.
They are meant to build intuition before moving to full training runs.

## Prereqs (macOS example)

If you're using the conda setup created earlier:

```bash
PYTHONPATH=. /Users/venkat/miniconda3/bin/conda run -n torchtitan-py311 python -V
```

## Scripts

### `scripts/simple_smoke.py`

Minimal TorchTitan model smoke test.

Purpose:
- Build a tiny Llama3 model.
- Run one forward/backward step.

Run:
```bash
PYTHONPATH=. /Users/venkat/miniconda3/bin/conda run -n torchtitan-py311 \
  python scripts/simple_smoke.py --device cpu
```

### `scripts/mesh_micro.py`

DeviceMesh + DTensor micro-example (DP/TP intuition).

Purpose:
- Show DP-style replication and TP-style sharding on 2 ranks.

Run:
```bash
PYTHONPATH=. /Users/venkat/miniconda3/bin/conda run -n torchtitan-py311 \
  torchrun --nproc_per_node=2 scripts/mesh_micro.py
```

### `scripts/parallel_dims_micro.py`

TorchTitan ParallelDims mesh construction micro-example.

Purpose:
- Build TorchTitan mesh dimensions and print mesh sizes.

Run:
```bash
PYTHONPATH=. /Users/venkat/miniconda3/bin/conda run -n torchtitan-py311 \
  torchrun --nproc_per_node=2 scripts/parallel_dims_micro.py
```
