# Copyright 2026 3LC Inc.
# SPDX-License-Identifier: Apache-2.0
"""The plugin on fakes of ``tlc``, of timm's model list and of its trainer, for tests that harness it as a worker does.

``tlc`` needs an API key to import, and timm and the trainer need torch, which CI does not install. The fakes
answer what the plan reads (a table's project, columns, classes, rows and newest revision; whether timm knows a
model, and its input size) and record what the plugin hands the trainer: the plan of each training or collection,
the run's name and root. They drive the callbacks the job passes the trainer as the trainer does (the run, each
batch, each epoch, the collection that follows).
"""

from __future__ import annotations

import sys
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest

PLUGIN_DIR = Path(__file__).resolve().parents[1] / "src" / "tlc_plugin_timm"
ROOT = "s3://bucket/root"
TRAIN = f"{ROOT}/Pets/datasets/pets/tables/train"
VAL = f"{ROOT}/Pets/datasets/pets/tables/val"
RUN = f"{ROOT}/Pets/runs/run-1"
# The parameter fields as 0.2.6's page saved them in a preset, before a person edits one: numbers as typed text and
# checkboxes as booleans, by that page's names.
PARAMS_0_2_6: dict[str, Any] = {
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
# The fields only training uses, which the page hides and leaves out of the body in Collect mode.
TRAIN_ONLY = frozenset({
    "epochs",
    "lr0",
    "weight_decay",
    "optimizer",
    "scheduler",
    "warmup_epochs",
    "auto_augment",
    "erasing",
    "mixup_alpha",
    "cutmix_alpha",
    "hflip",
    "color_jitter",
    "sampling_weights",
    "exclude_zero_weight_training",
    "collection_disable",
    "collection_epoch_start",
    "collection_epoch_interval",
    "copy_model_to_run",
})
# The body the page starts with its defaults for TRAIN and resnet18, as its page test pins it: the request's fields
# by their names (numbers as numbers, an empty number left out, the embeddings' dimensions as the select's text), the
# preset (none), the host's copy of the project, and the job's title, which the runtime sends from the check.
PAGE_BODY: dict[str, Any] = {
    "train_table_url": TRAIN,
    "val_table_url": "",
    "use_latest": False,
    "model_name": "resnet18",
    "mode": "train",
    "pretrained_model_url": "",
    "copy_model_to_run": True,
    "epochs": 20,
    "batch": 32,
    "workers": 8,
    "lr0": 0.001,
    "weight_decay": 0.0001,
    "optimizer": "adamw",
    "scheduler": "cosine",
    "warmup_epochs": 3,
    "auto_augment": "rand-m9-mstd0.5",
    "erasing": 0,
    "mixup_alpha": 0,
    "cutmix_alpha": 0,
    "hflip": True,
    "color_jitter": True,
    "project": "",
    "run": "",
    "image_embeddings_dim": "2",
    "image_embeddings_reducer": "umap",
    "collection_epoch_interval": 1,
    "image_embeddings_keep_full": False,
    "collect_loss": True,
    "collection_val_only": False,
    "sampling_weights": False,
    "exclude_zero_weight_training": False,
    "collection_disable": False,
    "config_id": "",
    "project_name": "Pets",
    "title": "pets/train · resnet18",
}


def page_body(**changes: Any) -> dict[str, Any]:
    """The page's body with ``changes``; in Collect mode, without the fields only training uses."""
    body = {**PAGE_BODY, **changes}
    if body["mode"] == "collect":
        body = {name: value for name, value in body.items() if name not in TRAIN_ONLY}
    return body


CLASSES = ["cat", "dog", "bird"]
# The models timm knows here, and their pretrained settings: an input size, whether it is the only one, and where
# the weights are ("" for none).
MODELS: dict[str, tuple[int, bool, str]] = {
    "resnet18": (224, False, "timm/resnet18.a1_in1k"),
    "resnet50": (224, False, "timm/resnet50.a1_in1k"),
    "vit_small_patch16_224": (224, True, "timm/vit_small_patch16_224.augreg_in21k"),
    "vit_small_patch16_384": (384, True, "timm/vit_small_patch16_384.augreg_in21k"),
    "botnet50ts_256": (256, True, ""),
}
# The tags of the pretrained weights timm has for the models above.
TAGS = {"a1_in1k", "augreg_in21k"}


@dataclass
class Table:
    """A 3LC table as the plan reads it: its project, columns, classes, labels and sample weights, and its newest
    revision or what finding it raises.

    The default is a table of 48 images in three named classes.
    """

    url: str
    project_name: str = "Pets"
    newest: str | BaseException = ""
    columns: list[str] = field(default_factory=lambda: ["image", "label", "weight"])
    classes: list[str] = field(default_factory=lambda: list(CLASSES))
    labels: list[int] = field(default_factory=lambda: [0, 1, 2] * 16)
    weights: list[float] | None = None

    def __len__(self) -> int:
        return len(self.labels)

    def latest(self) -> Table:
        if isinstance(self.newest, BaseException):
            raise self.newest
        return replace(self, url=self.newest or self.url)

    @property
    def weights_column_name(self) -> str | None:
        return "weight" if self.weights is not None else None

    def get_column_as_pyarrow_array(self, name: str) -> Any:
        values = {"label": self.labels, "weight": self.weights}[name]
        if values is None:
            raise KeyError(name)
        return SimpleNamespace(to_pylist=lambda: list(values))


def detected(table: Table) -> SimpleNamespace:
    """What the SDK's modality detection finds in a fake table: its image column, its labels and their names."""
    labelled = "label" in table.columns
    return SimpleNamespace(
        modality="classification" if labelled else "unknown",
        image_column="image" if "image" in table.columns else None,
        label_column="label" if labelled else None,
        class_names={str(number): name for number, name in enumerate(table.classes)} if labelled else {},
    )


def fake_timm() -> ModuleType:
    """timm as the plan reads it: whether it knows a model, and the model's pretrained settings."""

    def get_pretrained_cfg(name: str) -> Any:
        architecture, _, tag = name.partition(".")
        if tag and tag not in TAGS:
            msg = f"Invalid pretrained tag ({tag}) for {architecture}."
            raise RuntimeError(msg)
        size, fixed, weights = MODELS[architecture]
        return SimpleNamespace(
            input_size=(3, size, size), fixed_input_size=fixed, hf_hub_id=weights or None, url="", file=None
        )

    timm = ModuleType("timm")
    vars(timm).update(
        is_model=lambda name: name.partition(".")[0] in MODELS,
        models=SimpleNamespace(get_pretrained_cfg=get_pretrained_cfg),
    )
    return timm


@dataclass
class Run:
    """The run the stand-in trainer makes: its parameters and statuses."""

    url: str = RUN
    parameters: dict[str, Any] = field(default_factory=dict)
    statuses: list[str] = field(default_factory=list)

    def set_parameters(self, values: dict[str, Any]) -> None:
        self.parameters.update(values)

    def set_status_cancelled(self) -> None:
        self.statuses.append("cancelled")


@dataclass
class Trainer:
    """What the stand-in trainer was handed, and how it behaves.

    Attributes:
        calls: One entry per training or collection: ``mode``, the ``plan``, the ``run_name`` and ``root_url`` the
            job handed it, and the ``aliases`` registered while it ran.
        runs: The runs it made.
        tables: The tables there are, by URL; any other URL is a default table (see :class:`Table`) in
            ``project``, except one ending in ``-gone``, which can't be opened.
        aliases: The URL aliases registered with ``tlc``, by token.
        latest: The newest revision of a table, by URL, or what finding it raises; a table not listed is its
            own newest revision.
        project: The project of the default tables.
        between_batches: Called after each training batch, e.g. to stop the job part-way.
        failure: Raised by the trainer after its first batch.
        losses: The training and validation losses each epoch ends with.
    """

    calls: list[dict[str, Any]] = field(default_factory=list)
    runs: list[Run] = field(default_factory=list)
    tables: dict[str, Table] = field(default_factory=dict)
    aliases: dict[str, str] = field(default_factory=dict)
    latest: dict[str, str | BaseException] = field(default_factory=dict)
    project: str = "Pets"
    between_batches: Callable[[], None] | None = None
    failure: BaseException | None = None
    losses: tuple[float, float] = (0.5, 0.6)

    def open_table(self, url: str) -> Table:
        if url.endswith("-gone"):
            msg = f"No table at {url}"
            raise FileNotFoundError(msg)
        table = self.tables[url] if url in self.tables else Table(url, self.project)
        return replace(table, newest=self.latest.get(url, table.newest))

    def register_url_alias(self, *, token: str, path: str, force: bool = False) -> None:
        self.aliases[token] = path

    def unregister_url_alias(self, *, token: str) -> None:
        self.aliases.pop(token, None)

    def _started(self, mode: str, plan: Any, run_name: str, root_url: str, callbacks: dict[str, Any]) -> Run:
        self.calls.append({
            "mode": mode,
            "plan": plan,
            "run_name": run_name,
            "root_url": root_url,
            "aliases": dict(self.aliases),
        })
        run = Run()
        self.runs.append(run)
        callbacks["on_run"](run)
        return run

    def train(self, plan: Any, run_name: str, root_url: str, callbacks: dict[str, Any]) -> Any:
        """Train as the trainer reports it: the run, then two training batches and one validation batch per epoch,
        then the epoch's metrics, and the collection on the best model after the last epoch."""
        from tlc_plugin_timm.plan import Outcome

        run = self._started("train", plan, run_name, root_url, callbacks)
        on_epoch, on_status, cancelled = callbacks["on_epoch"], callbacks["on_status"], callbacks["is_cancelled"]
        epochs = plan.request.epochs
        train_loss, val_loss = self.losses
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
                    run.set_status_cancelled()
                    return Outcome(run)
            on_epoch(epoch, epochs, {"phase": "val", "batch": 1, "total_batches": 1, "batch_frac": 1.0})
            on_epoch(
                epoch,
                epochs,
                {
                    "train_loss": train_loss,
                    "val_loss": val_loss,
                    "val_acc": 80.0 + epoch,
                    "train_acc": 85.0,
                    "lr": 0.001,
                },
            )
        on_status(f"Collecting per-sample metrics (epoch {epochs})...")
        best = {"best_val_acc": 80.0 + epochs, "best_epoch": epochs}
        return Outcome(run, {**best, "train_loss": train_loss, "val_loss": val_loss})

    def collect(self, plan: Any, run_name: str, root_url: str, callbacks: dict[str, Any]) -> Any:
        """Collect as the trainer reports it: the run, one pass over the tables, then the run completed."""
        from tlc_plugin_timm.plan import Outcome

        run = self._started("collect", plan, run_name, root_url, callbacks)
        callbacks["on_status"]("Collecting per-sample metrics...")
        callbacks["on_status"](f"Collection completed: {RUN}")
        return Outcome(run)


@pytest.fixture
def trainer(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Trainer:
    """The fakes in place: ``tlc`` (its tables and URL aliases), the SDK's detection of a table's columns, timm's
    model list and the trainer module, and an empty legacy preset folder.

    The store moves the files of its legacy folder into itself when it is first made empty, and the folder is
    computed when ``config_store`` is imported, so it is pointed at an empty folder here: a real
    ``~/.3lc-training/timm-configs`` would otherwise be emptied into the test's store.
    """
    from tlc_plugin_sdk.shared import modality

    import tlc_plugin_timm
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
    monkeypatch.setitem(sys.modules, "timm", fake_timm())
    monkeypatch.setattr(modality, "detect_modality_from_table", detected)
    trainer = ModuleType("tlc_plugin_timm.trainer")
    vars(trainer).update(train=world.train, collect=world.collect)
    monkeypatch.setitem(sys.modules, "tlc_plugin_timm.trainer", trainer)
    # Where the trainer's own tests imported the real one, the package holds it, and an import reads it there.
    monkeypatch.setattr(tlc_plugin_timm, "trainer", trainer, raising=False)
    legacy = tmp_path / "legacy"
    legacy.mkdir()
    monkeypatch.setattr(config_store, "_LEGACY_DIR", legacy)
    return world


@pytest.fixture
def presets(tmp_path: Path) -> Path:
    """Where a harness given it as ``config_root`` keeps the plugin's presets: ``presets / "timm"``."""
    return tmp_path / "configs"
