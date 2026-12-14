# Copyright 2026 3LC Inc.
# SPDX-License-Identifier: Apache-2.0
"""The plugin on fakes of ``tlc`` and of its trainer, for tests that harness it as a worker does.

``tlc`` needs an API key to import, and the trainer needs torch and timm, which CI does not install. The
fakes record what the plugin hands them: the tables and parameters each training or collection gets, and
they drive the callbacks ``run_job`` passes the trainer as the trainer does (each batch, each epoch, the
collection that follows).
"""

from __future__ import annotations

import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest

PLUGIN_DIR = Path(__file__).resolve().parents[1] / "src" / "tlc_plugin_timm"
ROOT = "s3://bucket/root"
TRAIN = f"{ROOT}/Pets/datasets/pets/tables/train"
VAL = f"{ROOT}/Pets/datasets/pets/tables/val"
RUN = f"{ROOT}/Pets/runs/run-1"
# The parameter fields as today's page collects them before a person edits one: numbers as typed text,
# checkboxes as booleans, and the checkpoint switch the page adds itself. 0.2.6's page sent the same keys.
PAGE_PARAMS: dict[str, Any] = {
    "epochs": "20",
    "batch_size": "32",
    "num_workers": "8",
    "image_size": "224",
    "lr": "0.001",
    "weight_decay": "0.0001",
    "optimizer": "adamw",
    "scheduler": "cosine",
    "warmup_epochs": "3",
    "auto_augment": "rand-m9-mstd0.5",
    "reprob": "0.0",
    "mixup_alpha": "0.0",
    "cutmix_alpha": "0.0",
    "hflip": True,
    "color_jitter": True,
    "image_embeddings_dim": "2",
    "image_embeddings_reducer": "umap",
    "write_full_embeddings": False,
    "collection_epoch_start": "",
    "collection_interval": "1",
    "collect_loss": True,
    "sampling_weights": False,
    "exclude_zero_weight_training": False,
    "collection_val_only": False,
    "collection_disable": False,
    "copy_model_to_run": True,
}


@dataclass
class Table:
    """A 3LC table as ``run_job`` reads it: its project, and its newest revision or what finding it raises."""

    url: str
    project_name: str
    newest: str | BaseException

    def latest(self) -> Table:
        if isinstance(self.newest, BaseException):
            raise self.newest
        return Table(self.newest, self.project_name, self.newest)


@dataclass
class Trainer:
    """What the stand-in trainer was handed, and how it behaves.

    Attributes:
        calls: One entry per training or collection: ``mode``, the ``tables`` and ``params`` ``run_job`` handed
            it, and the ``aliases`` registered while it ran.
        aliases: The URL aliases registered with ``tlc``, by token.
        latest: The newest revision of a table, by URL, or what finding it raises; a table not listed is its
            own newest revision.
        project: The project every table is in.
        between_batches: Called after each training batch, e.g. to stop the job part-way.
        failure: Raised by the trainer after its first batch.
    """

    calls: list[dict[str, Any]] = field(default_factory=list)
    aliases: dict[str, str] = field(default_factory=dict)
    latest: dict[str, str | BaseException] = field(default_factory=dict)
    project: str = "Pets"
    between_batches: Callable[[], None] | None = None
    failure: BaseException | None = None

    def open_table(self, url: str) -> Table:
        return Table(url, self.project, self.latest.get(url, url))

    def register_url_alias(self, *, token: str, path: str, force: bool = False) -> None:
        self.aliases[token] = path

    def unregister_url_alias(self, *, token: str) -> None:
        self.aliases.pop(token, None)

    def train(self, tables: dict[str, Any], params: dict[str, Any], callbacks: dict[str, Any]) -> dict[str, Any]:
        """Train as the trainer reports it: two training batches and one validation batch per epoch, then the
        epoch's metrics, and the collection on the best model after the last epoch."""
        self.calls.append({
            "mode": "train",
            "tables": dict(tables),
            "params": dict(params),
            "aliases": dict(self.aliases),
        })
        on_epoch, on_status, cancelled = callbacks["on_epoch"], callbacks["on_status"], callbacks["is_cancelled"]
        epochs = int(params.get("epochs", 10))
        on_status("Starting training...")
        for epoch in range(1, epochs + 1):
            for batch in (1, 2):
                on_epoch(epoch, epochs, {"phase": "train", "batch": batch, "total_batches": 2, "batch_frac": batch / 2})
                if self.between_batches is not None:
                    self.between_batches()
                if self.failure is not None:
                    raise self.failure
                if cancelled():
                    on_status(f"Training stopped at epoch {epoch}/{epochs}")
                    return {"run_url": RUN, "final_metrics": {}}
            on_epoch(epoch, epochs, {"phase": "val", "batch": 1, "total_batches": 1, "batch_frac": 1.0})
            on_epoch(
                epoch,
                epochs,
                {"train_loss": 0.5, "val_loss": 0.6, "val_acc": 80.0 + epoch, "train_acc": 85.0, "lr": 0.001},
            )
        on_status(f"Collecting per-sample metrics (epoch {epochs})...")
        return {"run_url": RUN, "final_metrics": {"best_val_acc": 80.0 + epochs, "best_epoch": epochs}}

    def collect(self, tables: dict[str, Any], params: dict[str, Any], callbacks: dict[str, Any]) -> dict[str, Any]:
        """Collect as the trainer reports it: one pass over the tables, then the run completed."""
        self.calls.append({
            "mode": "collect",
            "tables": dict(tables),
            "params": dict(params),
            "aliases": dict(self.aliases),
        })
        callbacks["on_status"]("Collecting per-sample metrics...")
        callbacks["on_status"](f"Collection completed: {RUN}")
        return {"run_url": RUN, "final_metrics": {}}


@pytest.fixture
def trainer(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Trainer:
    """The fakes in place: ``tlc`` (its tables and URL aliases) and the trainer module, and an empty legacy
    preset folder.

    The store moves the files of its legacy folder into itself when it is first made empty, and the folder is
    computed when ``config_store`` is imported, so it is pointed at an empty folder here: a real
    ``~/.3lc-training/timm-configs`` would otherwise be emptied into the test's store.
    """
    from tlc_plugin_timm import config_store

    world = Trainer()
    tlc = ModuleType("tlc")
    vars(tlc).update(
        Table=SimpleNamespace(from_url=world.open_table),
        url=SimpleNamespace(
            get_alias_path=world.aliases.get,
            register_url_alias=world.register_url_alias,
            unregister_url_alias=world.unregister_url_alias,
        ),
    )
    monkeypatch.setitem(sys.modules, "tlc", tlc)
    trainer = ModuleType("tlc_plugin_timm.trainer")
    vars(trainer).update(train=world.train, collect=world.collect)
    monkeypatch.setitem(sys.modules, "tlc_plugin_timm.trainer", trainer)
    legacy = tmp_path / "legacy"
    legacy.mkdir()
    monkeypatch.setattr(config_store, "_LEGACY_DIR", legacy)
    return world


@pytest.fixture
def presets(tmp_path: Path) -> Path:
    """Where a harness given it as ``config_root`` keeps the plugin's presets: ``presets / "timm"``."""
    return tmp_path / "configs"
