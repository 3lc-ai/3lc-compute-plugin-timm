# Copyright 2026 3LC Inc.
# SPDX-License-Identifier: Apache-2.0
"""What a timm job runs with: the run body, the check's request and the MCP tool's arguments, in one model."""

from __future__ import annotations

import contextlib
from collections.abc import Mapping
from typing import Any, ClassVar, Literal, get_args

from pydantic import BaseModel, Field, field_validator, model_validator
from tlc_plugin_sdk.request import START_ONLY, WHEN, RunRequest, is_host_key
from tlc_plugin_sdk.shared.tables import table_label

from tlc_plugin_timm.config_store import PRESET_ID

Mode = Literal["train", "collect"]
#: What a start without a model is refused with.
NO_MODEL = "Name a timm model: pick one from the list, or name a Hugging Face Hub model (hf-hub:…)"
#: What a start from 0.2.6's page, left open across the update, is refused with.
EARLIER_PAGE = "This page is from an earlier version of timm: reload it"
#: A field only training uses: Collect runs the model once over the tables, and a body for it drops the field.
TRAIN_ONLY: dict[str, Any] = {WHEN: {"mode": ["train"]}}
#: The names the presets of timm's earlier pages give the request's fields.
RENAMED: Mapping[str, str] = {
    "num_workers": "workers",
    "batch_size": "batch",
    "image_size": "imgsz",
    "lr": "lr0",
    "collection_interval": "collection_epoch_interval",
    "reprob": "erasing",
    "write_full_embeddings": "image_embeddings_keep_full",
    "project_name": "project",
    "run_name": "run",
}
#: What a preset keeps beside its form (its id, name and dates), and what earlier pages detected and saved (the task,
#: the image and label columns), which the check finds: none of it is the request's.
NOT_FIELDS = frozenset({"id", "name", "created", "last_run", "task_type", "image_column", "label_column"})


class TimmRun(BaseModel):
    """The 3LC run a timm job made."""

    url: str = Field(description="The run's URL")
    name: str = Field(description="The run's name")
    metrics: dict[str, int | float] = Field(
        default_factory=dict,
        description="Once training has ended: the best validation accuracy in percent (best_val_acc), its epoch "
        "(best_epoch), and the last epoch's training and validation losses (train_loss, val_loss)",
    )


class TimmRequest(RunRequest):
    """Train a timm image classifier on a 3LC table, or collect 3LC metrics with one without training.

    Modes: train fine-tunes model_name, from timm's pretrained weights or the checkpoint pretrained_model_url
    names, on train_table_url for epochs passes, validating on val_table_url after each (without one it validates
    on the training table), then collects per-sample predictions, losses and image embeddings with the best epoch's
    model into a new 3LC run, which keeps that model; collect runs the model once over the tables and collects the
    same metrics into a new run. The tables need an image column, and training a label column of classes.
    Training takes a GPU and can take hours. The job reports the run as `run` as soon as it exists, with the best
    validation accuracy and the last losses once training has ended.
    """

    tool: ClassVar[str] = "train_timm"
    tool_title: ClassVar[str] = "Train or collect with a timm image classifier"
    outputs: ClassVar[Mapping[str, Any]] = {"run": TimmRun}
    run_field: ClassVar[str] = "run"

    train_table_url: str = Field(
        min_length=1, description="The 3LC table to train on, or to collect metrics on: images, and to train, classes"
    )
    val_table_url: str = Field(
        "",
        description="A 3LC table with the training table's columns, to validate on after each epoch and to collect "
        "metrics on as well; empty: validate on the training table",
    )
    use_latest: bool = Field(
        False, description="Use each table's latest revision when the job starts, instead of the revision given"
    )
    mode: Mode = Field("train", description="What to do; see the modes above")
    model_name: str = Field(
        "",
        description="The timm model by timm's name (resnet50, vit_small_patch16_224.augreg_in21k), or a model on "
        "the Hugging Face Hub (hf-hub:timm/resnet50.a1_in1k)",
        # The check finds the tables' task and columns without one; a start needs it.
        json_schema_extra={START_ONLY: NO_MODEL},
    )
    pretrained_model_url: str = Field(
        "",
        description="A checkpoint of model_name (.pt or .pth) to start from instead of timm's pretrained weights: "
        "a path on the machine the job runs on, or a URL 3LC reads there (s3://, gs://, abfs://)",
    )
    batch: int = Field(32, ge=1, le=512, description="Images per batch")
    workers: int = Field(8, ge=0, le=32, description="Data loader processes; 0 loads in the job's own process")
    imgsz: int | None = Field(
        None,
        ge=32,
        le=1024,
        description="The size in pixels images are scaled to; empty: the model's own input size, the only one a "
        "model of a fixed input size (a ViT) takes",
    )
    image_embeddings_dim: Literal[0, 2, 3] = Field(
        2, description="The dimensions of each image's embedding to collect: 0 collects none"
    )
    image_embeddings_reducer: Literal["umap", "pacmap"] = Field(
        "umap", description="How image embeddings are reduced to those dimensions"
    )
    image_embeddings_keep_full: bool = Field(False, description="Collect each image's unreduced embedding too")
    collect_loss: bool = Field(True, description="Collect each sample's loss")
    collection_val_only: bool = Field(False, description="Collect metrics on the validation table only")
    epochs: int = Field(
        20, ge=1, le=1000, description="How many passes over the training table", json_schema_extra=TRAIN_ONLY
    )
    lr0: float = Field(
        0.001, ge=0.00001, le=1.0, description="The learning rate after warmup", json_schema_extra=TRAIN_ONLY
    )
    weight_decay: float = Field(
        0.0001, ge=0.0, le=1.0, description="The optimizer's weight decay", json_schema_extra=TRAIN_ONLY
    )
    optimizer: Literal["adamw", "adam", "sgd", "lamb"] = Field(
        "adamw", description="The optimizer", json_schema_extra=TRAIN_ONLY
    )
    scheduler: Literal["cosine", "step", "plateau"] = Field(
        "cosine",
        description="How the learning rate falls after warmup: along a cosine to zero, to a tenth after each third "
        "of the epochs (step), or to a tenth once the validation loss stops falling (plateau)",
        json_schema_extra=TRAIN_ONLY,
    )
    warmup_epochs: int = Field(
        3,
        ge=0,
        le=50,
        description="The epochs over which the learning rate rises from a tenth of lr0 to lr0",
        json_schema_extra=TRAIN_ONLY,
    )
    auto_augment: Literal["", "rand-m9-mstd0.5", "rand-m15-mstd0.5", "trivialaugment"] = Field(
        "rand-m9-mstd0.5",
        description="The automatic augmentation of training images: RandAugment of magnitude 9 or 15, "
        "TrivialAugment, or empty for none",
        json_schema_extra=TRAIN_ONLY,
    )
    erasing: float = Field(
        0.0,
        ge=0.0,
        le=1.0,
        description="The probability of erasing a random rectangle of each training image",
        json_schema_extra=TRAIN_ONLY,
    )
    mixup_alpha: float = Field(
        0.0, ge=0.0, le=1.0, description="MixUp's strength; 0 mixes no images", json_schema_extra=TRAIN_ONLY
    )
    cutmix_alpha: float = Field(
        0.0, ge=0.0, le=1.0, description="CutMix's strength; 0 cuts no images", json_schema_extra=TRAIN_ONLY
    )
    hflip: bool = Field(True, description="Flip training images left to right at random", json_schema_extra=TRAIN_ONLY)
    color_jitter: bool = Field(
        True,
        description="Vary training images' brightness, contrast and saturation at random; not with TrivialAugment",
        json_schema_extra=TRAIN_ONLY,
    )
    sampling_weights: bool = Field(
        False, description="Sample the training table's rows by their sample weights", json_schema_extra=TRAIN_ONLY
    )
    exclude_zero_weight_training: bool = Field(
        False, description="Leave rows of sample weight 0 out of training", json_schema_extra=TRAIN_ONLY
    )
    collection_disable: bool = Field(
        False,
        description="Collect no per-sample metrics; the run still keeps each epoch's metrics and the best model",
        json_schema_extra=TRAIN_ONLY,
    )
    collection_epoch_start: int | None = Field(
        None,
        ge=1,
        le=1000,
        description="The first epoch after which metrics are collected while training as well; empty: only once "
        "training has ended, with the best epoch's model",
        json_schema_extra=TRAIN_ONLY,
    )
    collection_epoch_interval: int = Field(
        1,
        ge=1,
        le=100,
        description="Collect metrics every this many epochs from collection_epoch_start",
        json_schema_extra=TRAIN_ONLY,
    )
    copy_model_to_run: bool = Field(
        True,
        description="Copy the best epoch's model into the run's folder (best_model.pt)",
        json_schema_extra=TRAIN_ONLY,
    )
    project: str = Field("", description="The 3LC project the run goes into; empty: the train table's project")
    run: str = Field("", description="The run's name; empty: a new name")
    config_id: str = Field(
        "",
        description="The saved preset the page's form came from, whose last use the run records; leave it empty",
    )

    @model_validator(mode="before")
    @classmethod
    def _not_from_an_earlier_page(cls, data: object) -> object:
        # 0.2.6's page sends its form nested under project_config, which no field of this one takes.
        if isinstance(data, Mapping) and "project_config" in data:
            raise ValueError(EARLIER_PAGE)
        return data

    @field_validator("image_embeddings_dim", mode="before")
    @classmethod
    def _a_number(cls, value: object) -> object:
        # The page's select sends its value as text.
        if isinstance(value, str):
            try:
                return int(value)
            except ValueError:
                return value
        return value

    @field_validator("config_id")
    @classmethod
    def _a_presets_id(cls, value: str) -> str:
        if value and not PRESET_ID.fullmatch(value):
            msg = "This is not the id of a saved preset: leave it empty"
            raise ValueError(msg)
        return value

    def preset_name(self) -> str:
        """The name of the saved preset ``config_id`` names; empty when there is none, or it can't be read here."""
        if not self.config_id:
            return ""
        from tlc_plugin_timm.config_store import config_store

        with contextlib.suppress(Exception):
            preset = config_store().get_config(self.config_id)
            return preset.name if preset else ""
        return ""

    def title(self) -> str:
        """The preset's name when there is one, the run's name or the train table's, the model, and Collect."""
        parts = [
            self.preset_name(),
            self.run or table_label(self.train_table_url),
            self.model_name,
            "Collect" if self.mode == "collect" else "",
        ]
        return " · ".join(part for part in parts if part)


def _takes_empty(name: str) -> bool:
    """Whether the request's field ``name`` takes ``""``: text, or a choice of which empty is one."""
    annotation = TimmRequest.model_fields[name].annotation
    return annotation is str or "" in get_args(annotation)


def used_in(name: str, values: Mapping[str, Any]) -> bool:
    """Whether the request's field ``name`` is used in the modes ``values`` names (an unknown name is the model's)."""
    info = TimmRequest.model_fields.get(name)
    extra = info.json_schema_extra if info is not None and isinstance(info.json_schema_extra, dict) else {}
    when = extra.get(WHEN) or {}
    return all(
        values.get(field, TimmRequest.model_fields[field].get_default()) in modes for field, modes in when.items()
    )


def form_values(stored: Mapping[str, Any]) -> dict[str, Any]:
    """A saved preset as the request's fields, the form's values; never validated.

    A preset this page saved holds them under ``request``, as the page posts them. One an earlier page saved holds
    its form with its settings nested under ``params``, by their earlier names (:data:`RENAMED`). Values pass as
    stored, numbers as typed text too, for the model to take or refuse; an empty value of a field that takes no text
    is left out, as the page leaves an empty number out. Left out as well: the host's keys at every level, what an
    earlier page detected and a preset keeps beside its form (:data:`NOT_FIELDS`), and the fields the form's mode
    doesn't use.
    """
    request = stored.get("request")
    form: Mapping[str, Any] = request if isinstance(request, Mapping) and request else stored
    params = form.get("params")
    values: dict[str, Any] = {}
    for key, value in [*form.items(), *(params.items() if isinstance(params, Mapping) else ())]:
        name = RENAMED.get(key, key)
        if name in ("params", "request") or name in NOT_FIELDS or is_host_key(name):
            continue
        if value == "" and name in TimmRequest.model_fields and not _takes_empty(name):
            continue
        values[name] = value
    return {name: value for name, value in values.items() if used_in(name, values)}
