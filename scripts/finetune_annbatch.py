"""Jointly fine-tune a pretrained scConcept on several stores streamed by annbatch.

    python scripts/finetune_annbatch.py CACHE_DIR MODEL_NAME OUT --steps 2000 --stores a.zarr b.zarr ...

The model, tokenizer, collate and optimizer are scConcept's (as ``scConcept.train`` builds them); only the batches
come from :class:`concept.data.annbatch.AnnbatchBatches`. ``OUT`` gets Lightning's ``metrics.csv`` and the weights.
"""

from __future__ import annotations

import argparse
import json
import time

import lightning as L
import torch
from lightning.pytorch.loggers import CSVLogger
from omegaconf import OmegaConf

from concept import scConcept
from concept.data.annbatch import AnnbatchBatches
from concept.data.collate import Collate

KEYS = [
    "max_tokens",
    "min_tokens",
    "panel_selection",
    "panel_selection_mixed_prob",
    "panel_filter_regex",
    "panel_size_min",
    "panel_size_max",
    "panel_overlap",
    "panel_max_drop_rate",
    "feature_max_drop_rate",
    "qc_threshold",
    "max_total_seq_length",
]


class Throughput(L.Callback):
    """Logs training steps per second, from step 10 on."""

    def __init__(self):
        self.t0, self.steps = None, 0

    def on_train_batch_end(self, trainer, *args):
        """Every 100 steps, the rate since step 10."""
        if trainer.global_step == 10:
            self.t0, self.steps = time.perf_counter(), trainer.global_step
        if self.t0 and trainer.global_step % 100 == 0:
            rate = (trainer.global_step - self.steps) / (time.perf_counter() - self.t0)
            trainer.logger.log_metrics({"steps_per_s": rate}, step=trainer.global_step)


def main() -> None:
    """Load the model, stream the stores, train, save the weights."""
    ap = argparse.ArgumentParser()
    ap.add_argument("cache_dir")
    ap.add_argument("model_name")
    ap.add_argument("out")
    ap.add_argument("--stores", nargs="+", required=True)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--gene-id-column", default="ensembl_id")
    ap.add_argument("--species", default="hsapiens")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    concept = scConcept(cache_dir=args.cache_dir)
    concept.load_config_and_model(model_name=args.model_name)
    cfg = concept.cfg
    kwargs = OmegaConf.to_container(cfg.datamodule.dataset, resolve=True)["train"]
    collate = Collate(
        tokenizer=concept.tokenizer,
        panels_path=concept.panels_dir,
        split_input=True,
        gene_sampling_strategy=cfg.datamodule.gene_sampling_strategy,
        model_speed_sanity_check=False,
        stage="train",
        **{k: kwargs[k] for k in KEYS if k in kwargs},
    )
    batches = AnnbatchBatches(
        args.stores,
        concept.tokenizer,
        collate,
        species=args.species,
        gene_id_column=args.gene_id_column,
        batch_size=args.batch_size,
        normalization=cfg.datamodule.normalization,
    )
    print(
        json.dumps(
            {"stores": args.stores, "cells": batches.n_obs, "tokens_per_store": [len(t) for t in batches.tokens]}
        ),
        flush=True,
    )

    model = concept.model
    model.world_size, model.val_loader_names = 1, []
    model.train()
    trainer = L.Trainer(
        max_steps=args.steps,
        logger=CSVLogger(args.out, name="", version=""),
        accelerator="auto",
        devices=1,
        precision="bf16-mixed",
        log_every_n_steps=25,
        callbacks=[Throughput()],
        enable_checkpointing=False,
        enable_progress_bar=False,
        limit_val_batches=0,
    )
    trainer.fit(model, torch.utils.data.DataLoader(batches, batch_size=None, num_workers=args.workers))
    torch.save(model.state_dict(), f"{args.out}/model_state.pt")


if __name__ == "__main__":
    main()
