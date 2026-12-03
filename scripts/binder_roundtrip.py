"""Saves a pretrained scConcept through ``concept.binder`` and checks the reloaded model embeds cells identically.

``python scripts/binder_roundtrip.py CACHE_DIR MODEL_NAME STORE OUT``
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import anndata as ad
import numpy as np
import zarr

from concept import binder, scConcept


def main(cache_dir: str, model_name: str, store: str, out: str) -> None:
    """Embed 512 cells, save and reload the model, embed them again and compare."""
    concept = scConcept(cache_dir=cache_dir)
    concept.load_config_and_model(model_name=model_name)
    g = zarr.open_group(store, mode="r")
    adata = ad.AnnData(X=ad.io.sparse_dataset(g["X"])[:512], var=ad.io.read_elem(g["var"]))
    kw = {"species": "hsapiens", "num_workers": 0, "batch_size": 64}
    before = concept.extract_embeddings(adata, **kw)["cls_cell_emb"]
    binder.save(concept, out, overwrite=True)
    model, tokenizer = binder.load(out)
    concept.model, concept.tokenizer = model.to(concept.device), tokenizer
    after = concept.extract_embeddings(adata, **kw)["cls_cell_emb"]
    files = {str(p.relative_to(out)): p.stat().st_size for p in Path(out).rglob("*") if p.is_file()}
    print(json.dumps({"cells": len(before), "max_abs_diff": float(np.abs(before - after).max()), "files": files}))


if __name__ == "__main__":
    main(*sys.argv[1:])
