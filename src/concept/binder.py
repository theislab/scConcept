"""scConcept in modelbinder's Hub layout.

``config.json`` holds the model config and the gene vocabulary, ``module/model.safetensors`` the weights.
Nothing is pickled, and the folder uploads to the Hub as it is.

.. code-block:: python

    concept = scConcept()
    concept.load_config_and_model(model_name="corpus40M-model30M")
    save(concept, "folder")  # then HfApi().upload_folder(repo_id=..., folder_path="folder")
    model, tokenizer = load("folder")  # or a Hub repo id
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from modelbinder.pretrained import load_pretrained, save_pretrained
from modelbinder.registry import Component, component
from omegaconf import OmegaConf

from concept.dataset import MultiSpeciesTokenizer
from concept.model import ContrastiveModel
from concept.utils import create_placeholder_vocabulary


@component("scconcept.contrastive")
class ContrastiveModelConfig(Component):
    """What a saved :class:`~concept.model.ContrastiveModel` is: its config and the genes its tokens stand for."""

    model: dict[str, Any]
    """The model's config (``cfg.model``)."""
    gene_mappings: dict[str, dict[str, int]]
    """Per species, gene ID to token, special tokens included."""
    pretrained_vocabulary: bool = False
    """Whether the model was built with pretrained gene embeddings; their tensors are in the weights."""

    def build(self) -> tuple[ContrastiveModel, MultiSpeciesTokenizer]:
        """The model, with fresh weights, and the tokenizer for its genes."""
        tokenizer = MultiSpeciesTokenizer(self.gene_mappings)
        config = OmegaConf.create(self.model)
        vocabularies = (
            create_placeholder_vocabulary(tokenizer, config.dim_pretrained_vocab)
            if self.pretrained_vocabulary
            else None
        )
        model = ContrastiveModel(
            config=config,
            pad_token_id=tokenizer.PAD_TOKEN,
            cls_token_id=tokenizer.CLS_TOKEN,
            vocab_sizes=tokenizer.vocab_sizes,
            pretrained_vocabularies=vocabularies,
        )
        return model, tokenizer


def save(concept, path: str | Path, *, overwrite: bool = False) -> None:
    """Writes a loaded :class:`~concept.api.scConcept`'s model to the folder ``path``."""
    tokenizer = concept.tokenizer
    spec = ContrastiveModelConfig(
        model=OmegaConf.to_container(concept.cfg.model, resolve=True),
        gene_mappings={
            sp: {str(k): int(v) for k, v in tokenizer.get_tokenizer(sp).gene_mapping.items()}
            for sp in tokenizer.species
        },
        pretrained_vocabulary=bool(getattr(concept.model.gene_token_encoder, "pretrained_vocabulary_available", False)),
    )
    save_pretrained(path, spec, {"module": concept.model.state_dict()}, overwrite=overwrite)


def load(path_or_repo_id: str | Path, *, revision: str | None = None) -> tuple[ContrastiveModel, MultiSpeciesTokenizer]:
    """The model (weights loaded, in eval mode) and its tokenizer, from a folder or a Hub repo id."""
    spec, states = load_pretrained(path_or_repo_id, revision=revision)
    if not isinstance(spec, ContrastiveModelConfig):
        raise TypeError(f"{path_or_repo_id} holds a {type(spec).__name__}, not an scConcept model.")
    model, tokenizer = spec.build()
    model.load_state_dict(states["module"])
    return model.eval(), tokenizer
