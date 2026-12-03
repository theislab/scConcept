"""Training batches streamed by annbatch instead of lamin-dataloader.

Each dataset keeps its own genes: it gets its own annbatch loader, and its measured genes are mapped to the
species' tokens once, as :class:`~lamin_dataloader.TokenizedDataset` does. Every batch comes from one dataset,
drawn in proportion to its cells (the ``within_group_sampling: dataset`` default), so all cells of a batch share
one gene list, which :class:`~concept.data.collate.Collate` requires. Nothing is rewritten on disk.

.. code-block:: python

    batches = AnnbatchBatches(paths, concept.tokenizer, collate, species="hsapiens", gene_id_column="ensembl_id")
    lightning.Trainer(max_steps=1000).fit(concept.model, torch.utils.data.DataLoader(batches, batch_size=None))
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import anndata as ad
import numpy as np
import torch
import zarr
from annbatch import Loader
from lamin_dataloader.utils import normalize


class AnnbatchBatches(torch.utils.data.IterableDataset):
    """Collated scConcept batches from zarr stores (CSR ``X``), one dataset per batch, without end.

    :param paths: The stores. Each may have its own genes.
    :param tokenizer: The model's :class:`~concept.dataset.MultiSpeciesTokenizer`.
    :param collate: The model's :class:`~concept.data.collate.Collate`, applied to each batch's cells.
    :param gene_id_column: The ``var`` column holding the tokenizer's gene IDs; ``var_names`` where it is absent.
    :param chunk_size: Contiguous rows per annbatch read; ``preload_nchunks`` chunks are shuffled together.
    """

    def __init__(
        self,
        paths: Sequence[str],
        tokenizer,
        collate: Callable[[list[dict]], dict],
        *,
        species: str = "hsapiens",
        gene_id_column: str | None = None,
        batch_size: int = 128,
        chunk_size: int = 64,
        preload_nchunks: int = 32,
        normalization: str = "log1p",
        seed: int = 0,
    ) -> None:
        self.paths, self.collate, self.species = list(paths), collate, species
        self.normalization, self.seed = normalization, seed
        self.loader_kwargs = {"batch_size": batch_size, "chunk_size": chunk_size, "preload_nchunks": preload_nchunks}
        self.datasets, self.tokens, self.columns, self.n_obs = [], [], [], []
        for path in self.paths:
            group = zarr.open_group(path, mode="r")
            var = ad.io.read_elem(group["var"])
            genes = (var[gene_id_column] if gene_id_column in var.columns else var.index).astype(str).to_numpy()
            tokens = tokenizer.encode(genes, species)
            (columns,) = np.nonzero(tokens != tokenizer.NOT_FOUND)
            if not len(columns):
                raise ValueError(f"{path} has no gene in the {species} vocabulary.")
            x = ad.io.sparse_dataset(group["X"])
            self.datasets.append(x)
            self.tokens.append(tokens[columns])
            self.columns.append(columns)
            self.n_obs.append(x.shape[0])

    def __iter__(self):
        """Each DataLoader worker streams with its own seed, so workers do not repeat each other's batches."""
        info = torch.utils.data.get_worker_info()
        worker = 0 if info is None else info.id
        loaders = [
            Loader(
                **self.loader_kwargs,
                shuffle=True,
                drop_last=True,
                preload_to_gpu=False,
                rng=np.random.default_rng([self.seed, worker, i]),
            ).add_dataset(x)
            for i, x in enumerate(self.datasets)
        ]
        rng = np.random.default_rng([self.seed, worker, len(self.paths)])
        weights = np.asarray(self.n_obs, dtype=float) / sum(self.n_obs)
        streams = [iter(loader) for loader in loaders]
        while True:
            d = int(rng.choice(len(streams), p=weights))
            try:
                batch = next(streams[d])
            except StopIteration:  # this dataset's epoch ended: start the next one
                streams[d] = iter(loaders[d])
                batch = next(streams[d])
            values = normalize(batch["X"][:, self.columns[d]].toarray().astype(np.float32), self.normalization)
            yield self.collate(
                [
                    {"tokens": self.tokens[d], "values": row, "species": self.species, "dataset_path": self.paths[d]}
                    for row in values
                ]
            )
