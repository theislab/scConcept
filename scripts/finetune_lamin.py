"""The same joint fine-tune through scConcept's own ``train`` (lamin-dataloader), a baseline for the annbatch path.

Stores are read into memory (``InMemoryCollection``): lamin's on-disk collection needs a lamin hub account.

    python scripts/finetune_lamin.py CACHE_DIR MODEL_NAME OUT --steps 600 --stores a.zarr b.zarr ...
"""

from __future__ import annotations

import argparse
import time

import anndata as ad

from concept import scConcept

ap = argparse.ArgumentParser()
ap.add_argument("cache_dir")
ap.add_argument("model_name")
ap.add_argument("out")
ap.add_argument("--stores", nargs="+", required=True)
ap.add_argument("--steps", type=int, default=600)
ap.add_argument("--batch-size", type=int, default=128)
ap.add_argument("--workers", type=int, default=8)
args = ap.parse_args()
concept = scConcept(cache_dir=args.cache_dir)
concept.load_config_and_model(model_name=args.model_name)
start = time.perf_counter()
adatas = [ad.read_zarr(path) for path in args.stores]
print(f"read {sum(a.n_obs for a in adatas)} cells into memory in {time.perf_counter() - start:.1f} s", flush=True)
start = time.perf_counter()
concept.train(
    adatas,
    species=["hsapiens"] * len(args.stores),
    max_steps=args.steps,
    batch_size=args.batch_size,
    num_workers=args.workers,
    save_dir=args.out,
)
print(
    f"steps {args.steps} wall_s {time.perf_counter() - start:.1f} steps_per_s {args.steps / (time.perf_counter() - start):.3f}"
)
