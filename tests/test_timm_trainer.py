# Copyright 2026 3LC Inc.
# SPDX-License-Identifier: Apache-2.0
"""The trainer itself, with real torch and timm, on tables and a run faked at ``tlc``'s boundary.

CI installs the plugin without its ``[timm]`` extra, so this file is skipped there; it runs in a venv that has
torch and timm (``~/.venvs/timm-trainer``). ``tlc`` needs an API key to import, so the tables, the run and what
the trainer writes to it are fakes: a few small images in two classes, and a run in ``tmp_path``.

The model is ``resnet18`` started from a checkpoint the test writes, never a download. Its classifier always
answers the first class, and the learning rate is zero unless a test says otherwise, so every epoch validates
alike: the best epoch is the first, which lets a test place it on or off a collection schedule.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest

torch = pytest.importorskip("torch")
timm = pytest.importorskip("timm")
from PIL import Image  # noqa: E402  (after the skips: Pillow comes with torchvision)

from tlc_plugin_timm import trainer as timm_trainer  # noqa: E402

TRAIN = "/data/pets/train"
VAL = "/data/pets/val"
CLASSES = {0: "cat", 1: "dog"}


@dataclass
class Table:
    """A 3LC table as the trainer reads it: rows of an image and a label, a value map, a schema."""

    url: str
    rows: list[dict[str, Any]]
    value_map: dict[int, str] = field(default_factory=lambda: dict(CLASSES))
    views: list[View] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.rows)

    def get_value_map(self, column: str) -> dict[int, str]:
        return self.value_map

    def get_column_as_pyarrow_array(self, column: str) -> Any:
        return SimpleNamespace(to_pylist=lambda: [row[column] for row in self.rows])

    def with_transform(self, transform: Any) -> View:
        self.views.append(View(self, transform))
        return self.views[-1]

    @property
    def rows_schema(self) -> Any:
        return SimpleNamespace(values={"label": SimpleNamespace(value_map=self.value_map)})


@dataclass
class View:
    """``Table.with_transform``: the rows, each through the transform, as a torch dataset."""

    table: Table
    transform: Any

    def __len__(self) -> int:
        return len(self.table)

    def __getitem__(self, index: int) -> Any:
        return self.transform(self.table.rows[index])


@dataclass
class Run:
    """A 3LC run: its statuses in order, each ``add_metrics`` call, and its parameters."""

    url: str
    statuses: list[str] = field(default_factory=list)
    metrics: list[dict[str, Any]] = field(default_factory=list)
    parameters: dict[str, Any] = field(default_factory=dict)

    def set_status_collecting(self) -> None:
        self.statuses.append("collecting")

    def set_status_completed(self) -> None:
        self.statuses.append("completed")

    def set_status_cancelled(self) -> None:
        self.statuses.append("cancelled")

    def set_parameters(self, values: dict[str, Any]) -> None:
        self.parameters.update(values)

    def add_metrics(
        self, metrics: dict[str, Any], *, foreign_table_url: str, schema: Any = None, constants: Any = None
    ) -> None:
        self.metrics.append({
            "table": foreign_table_url,
            "columns": sorted(metrics),
            "rows": {len(values) for values in metrics.values()},
            "schema": sorted(schema or {}),
            "constants": constants,
        })


@dataclass
class World:
    """What the trainer did: the runs it made (with ``tlc.init``'s arguments), what it logged, its status lines,
    its epoch reports, and when it is told to stop."""

    home: Path
    tables: dict[str, Table] = field(default_factory=dict)
    inits: list[dict[str, Any]] = field(default_factory=list)
    runs: list[Run] = field(default_factory=list)
    logged: list[dict[str, Any]] = field(default_factory=list)
    status: list[str] = field(default_factory=list)
    epochs: list[tuple[int, int, dict[str, Any]]] = field(default_factory=list)
    stop_after_batches: int | None = None

    def init(self, **kwargs: Any) -> Run:
        self.inits.append(kwargs)
        run = Run(str(self.home / "runs" / f"run-{len(self.runs) + 1}"))
        self.runs.append(run)
        return run

    @property
    def run(self) -> Run:
        (run,) = self.runs
        return run

    def callbacks(self) -> dict[str, Any]:
        def on_epoch(epoch: int, total: int, metrics: dict[str, Any]) -> None:
            self.epochs.append((epoch, total, dict(metrics)))

        def is_cancelled() -> bool:
            batches = sum(1 for _, _, metrics in self.epochs if metrics.get("phase") == "train")
            return self.stop_after_batches is not None and batches >= self.stop_after_batches

        return {"on_epoch": on_epoch, "on_status": self.status.append, "is_cancelled": is_cancelled}

    def batches(self, phase: str) -> list[tuple[int, int, int]]:
        """The batch reports of a phase: epoch, batch and batches in the epoch."""
        return [(e, m["batch"], m["total_batches"]) for e, _, m in self.epochs if m.get("phase") == phase]

    def ends(self) -> list[dict[str, Any]]:
        """The epoch reports: each epoch's metrics."""
        return [metrics for _, _, metrics in self.epochs if "phase" not in metrics]


def _images(count: int) -> list[dict[str, Any]]:
    """``count`` small images, alternately dark (cat) and light (dog)."""
    return [
        {"image": Image.new("RGB", (32, 32), (40, 40, 40) if i % 2 == 0 else (220, 220, 220)), "label": i % 2}
        for i in range(count)
    ]


@pytest.fixture
def world(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> World:
    made = World(tmp_path)
    made.tables = {TRAIN: Table(TRAIN, _images(8)), VAL: Table(VAL, _images(4))}
    tlc = ModuleType("tlc")
    vars(tlc).update(
        Table=SimpleNamespace(from_url=lambda url: made.tables[url]),
        Url=lambda url: SimpleNamespace(to_absolute=lambda: str(url)),
        init=made.init,
        log=made.logged.append,
        schemas=SimpleNamespace(Float32Schema=lambda **kwargs: SimpleNamespace(**kwargs)),
    )
    monkeypatch.setitem(sys.modules, "tlc", tlc)
    return made


def _checkpoint(tmp_path: Path, classes: int = 2, answer: int = 0) -> str:
    """A resnet18 whose classifier answers one class (the first) whatever the image, saved as a state dict."""
    model = timm.create_model("resnet18", pretrained=False, num_classes=classes)
    with torch.no_grad():
        model.fc.weight.zero_()
        model.fc.bias.zero_()
        model.fc.bias[answer] = 1.0
    path = tmp_path / f"resnet18-{classes}-{answer}.pt"
    torch.save(model.state_dict(), path)
    return str(path)


def _params(tmp_path: Path, **changes: Any) -> dict[str, Any]:
    """The parameters as ``run_job`` hands them for today's page's defaults, on small, fast settings."""
    return {
        "epochs": "2",
        "batch_size": "4",
        "num_workers": "0",
        "image_size": "32",
        "lr": "0",
        "weight_decay": "0.0001",
        "optimizer": "adamw",
        "scheduler": "cosine",
        "warmup_epochs": "1",
        "auto_augment": "rand-m9-mstd0.5",
        "reprob": "0.0",
        "mixup_alpha": "0.0",
        "cutmix_alpha": "0.0",
        "hflip": True,
        "color_jitter": True,
        "image_embeddings_dim": "0",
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
        "pretrained_model_url": _checkpoint(tmp_path),
        "_project_name": "Pets",
        "_project_root_url": str(tmp_path / "root"),
        "_run_name": "first",
        "_task_type": "classification",
        "_image_column": "image",
        "_label_column": "label",
        "_model_name": "resnet18",
        **changes,
    }


def _train(world: World, tmp_path: Path, tables: dict[str, Any] | None = None, **changes: Any) -> dict[str, Any]:
    tables = tables or {"train": TRAIN, "val": VAL}
    return timm_trainer.train(tables, _params(tmp_path, **changes), world.callbacks())


def _collect(world: World, tmp_path: Path, **changes: Any) -> dict[str, Any]:
    return timm_trainer.collect({"train": TRAIN, "val": VAL}, _params(tmp_path, **changes), world.callbacks())


PREDICTIONS = ["confidence", "loss", "predicted"]


def test_train_trains_collects_the_best_model_and_saves_it_to_the_run(world: World, tmp_path: Path) -> None:
    result = _train(world, tmp_path, image_embeddings_dim="2")

    assert world.inits == [
        {
            "project_name": "Pets",
            "root_url": str(tmp_path / "root"),
            "run_name": "first",
            "description": "timm resnet18 training",
        }
    ]
    run = world.run
    assert result == {"run_url": run.url, "final_metrics": {"best_val_acc": 50.0, "best_epoch": 1}}
    # Eight rows in batches of four, the last batch dropped when short; four validation rows in one batch.
    assert world.batches("train") == [(1, 1, 2), (1, 2, 2), (2, 1, 2), (2, 2, 2)]
    assert world.batches("val") == [(1, 1, 1), (2, 1, 1)]
    assert [sorted(metrics) for metrics in world.ends()] == [
        ["lr", "train_acc", "train_loss", "val_acc", "val_loss"]
    ] * 2
    assert [metrics["val_acc"] for metrics in world.ends()] == [50.0, 50.0]
    assert [sorted(logged) for logged in world.logged] == [["epoch", "train_loss", "val_accuracy", "val_loss"]] * 2

    # The best model's predictions and reduced embeddings on both tables, tagged with its epoch.
    assert run.metrics == [
        {
            "table": table,
            "columns": ["confidence", "embeddings", "loss", "predicted"],
            "rows": {rows},
            "schema": ["embeddings", "predicted"],
            "constants": {"epoch": 1},
        }
        for table, rows in ((TRAIN, 8), (VAL, 4))
    ]
    assert run.statuses == ["collecting", "completed"]
    assert (Path(run.url) / "model" / "best_model.pt").is_file()
    assert run.parameters == {
        "model_name": "resnet18",
        "model_path": "model/best_model.pt",
        "model_source": _params(tmp_path)["pretrained_model_url"],
    }
    assert "Restored best model from epoch 1 (val_acc=50.00%)" in world.status


def test_collect_runs_the_checkpoint_on_both_tables(world: World, tmp_path: Path) -> None:
    result = _collect(world, tmp_path)

    assert world.inits == [
        {
            "project_name": "Pets",
            "root_url": str(tmp_path / "root"),
            "run_name": "first",
            "description": "timm resnet18 collection",
        }
    ]
    run = world.run
    assert result == {"run_url": run.url, "final_metrics": {}}
    assert world.epochs == []
    assert run.metrics == [
        {"table": TRAIN, "columns": PREDICTIONS, "rows": {8}, "schema": ["predicted"], "constants": None},
        {"table": VAL, "columns": PREDICTIONS, "rows": {4}, "schema": ["predicted"], "constants": None},
    ]
    assert run.statuses == ["collecting", "completed"]
    # Collect keeps no model in the run.
    assert not (Path(run.url) / "model").exists()


def test_collect_refuses_a_checkpoint_for_another_class_count(world: World, tmp_path: Path) -> None:
    # Training starts a new classifier for such a checkpoint; collection would have to predict with one never
    # trained, so the load fails as torch words it, before any run is made.
    with pytest.raises(RuntimeError, match=r"size mismatch for fc\.weight"):
        _collect(world, tmp_path, pretrained_model_url=_checkpoint(tmp_path, classes=5))
    assert world.inits == []


def test_a_run_without_a_root_or_a_name_leaves_them_to_tlc(world: World, tmp_path: Path) -> None:
    _train(world, tmp_path, epochs="1", _project_root_url="", _run_name="")
    _collect(world, tmp_path, _project_root_url="", _run_name="")
    assert [(init["root_url"], init["run_name"]) for init in world.inits] == [(None, None)] * 2


def test_without_a_validation_table_train_validates_and_collects_on_the_training_table(
    world: World, tmp_path: Path
) -> None:
    _train(world, tmp_path, tables={"train": TRAIN, "val": None})

    assert "No validation table — using train table for validation." in world.status
    assert world.batches("val") == [(1, 1, 2), (1, 2, 2), (2, 1, 2), (2, 2, 2)]
    assert [metrics["table"] for metrics in world.run.metrics] == [TRAIN]


def test_val_only_collection_collects_on_the_validation_table(world: World, tmp_path: Path) -> None:
    _collect(world, tmp_path, collection_val_only=True, collect_loss=False)
    assert [(m["table"], m["columns"]) for m in world.run.metrics] == [(VAL, ["confidence", "predicted"])]


def test_periodic_collection_tags_each_pass_with_its_epoch(world: World, tmp_path: Path) -> None:
    # Every epoch from the second, but never the last: the pass after training collects the best model.
    _train(world, tmp_path, epochs="3", collection_epoch_start="2", collection_interval="1")

    assert [metrics["constants"] for metrics in world.run.metrics] == [{"epoch": 2}] * 2 + [{"epoch": 1}] * 2
    assert world.run.statuses == ["collecting", "completed"]


def test_a_run_whose_best_epoch_a_periodic_pass_collected_is_completed(world: World, tmp_path: Path) -> None:
    # Every epoch from the first but the last: the best epoch (the first) is collected while training, so the
    # pass after training is left out.
    _train(world, tmp_path, epochs="3", collection_epoch_start="1", collection_interval="1")

    assert [metrics["constants"] for metrics in world.run.metrics] == [{"epoch": 1}] * 2 + [{"epoch": 2}] * 2
    assert world.run.statuses == ["completed"]
    assert f"Run completed: {world.run.url}" in world.status


def test_disable_collection_still_makes_completes_and_keeps_the_run(world: World, tmp_path: Path) -> None:
    result = _train(world, tmp_path, collection_disable=True, collection_epoch_start="1")

    # Only the per-sample collection is left out: the run gets each epoch's metrics and the best model.
    assert len(world.inits) == 1
    run = world.run
    assert result["run_url"] == run.url
    assert run.metrics == []
    assert len(world.logged) == 2
    assert run.statuses == ["completed"]
    assert (Path(run.url) / "model" / "best_model.pt").is_file()


def test_plateau_warms_up_then_holds_the_rate_while_the_loss_has_not_stalled(world: World, tmp_path: Path) -> None:
    _train(world, tmp_path, epochs="3", lr="0.001", warmup_epochs="2", scheduler="plateau")

    # Each epoch reports the rate the next one trains at: the warmup's ramp from a tenth, then the full rate.
    assert [metrics["lr"] for metrics in world.ends()] == [0.00055, 0.001, 0.001]


def test_plateau_cuts_the_rate_once_the_validation_loss_stalls() -> None:
    optimizer = torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=0.1)
    scheduler = timm_trainer._create_scheduler(optimizer, "plateau", epochs=30, warmup_epochs=0, steps_per_epoch=1)

    # The first loss is the best so far; the rate holds while no epoch beats it for the patience's epochs.
    for _ in range(1 + timm_trainer.PLATEAU_PATIENCE):
        scheduler.step(1.0)
    assert optimizer.param_groups[0]["lr"] == 0.1
    scheduler.step(1.0)
    assert optimizer.param_groups[0]["lr"] == pytest.approx(0.1 * timm_trainer.PLATEAU_FACTOR)


def test_trivialaugment_trains_with_torchvisions_policy(world: World, tmp_path: Path) -> None:
    result = _train(world, tmp_path, epochs="1", auto_augment="trivialaugment")

    assert result["final_metrics"] == {"best_val_acc": 50.0, "best_epoch": 1}
    assert world.run.statuses == ["collecting", "completed"]
    # The training view's transform: the crop and flip, the policy, then the tensor steps.
    stages = world.tables[TRAIN].views[0].transform.transform.transforms
    assert [type(stage).__name__ for stage in stages] == ["Compose", "TrivialAugmentWide", "Compose"]


def test_a_checkpoint_for_another_class_count_trains_a_new_classifier(world: World, tmp_path: Path) -> None:
    _train(world, tmp_path, epochs="1", pretrained_model_url=_checkpoint(tmp_path, classes=5))

    # The new classifier starts from random weights, so what it scores varies; that the epoch ran is the point.
    assert "The checkpoint's classifier has another class count: training a new one (fc.weight, fc.bias)" in (
        world.status
    )
    assert len(world.ends()) == 1
    assert world.run.statuses == ["collecting", "completed"]


def test_a_run_that_never_validates_above_zero_keeps_its_first_epoch(world: World, tmp_path: Path) -> None:
    # A third class no row has, which the classifier always answers: every epoch validates at 0%. The best epoch
    # is the first with the highest accuracy, 0% too.
    for table in world.tables.values():
        table.value_map = {**CLASSES, 2: "bird"}
    result = _train(world, tmp_path, pretrained_model_url=_checkpoint(tmp_path, classes=3, answer=2))

    run = world.run
    assert [metrics["val_acc"] for metrics in world.ends()] == [0.0, 0.0]
    assert result["final_metrics"] == {"best_val_acc": 0.0, "best_epoch": 1}
    assert "Restored best model from epoch 1 (val_acc=0.00%)" in world.status
    assert [metrics["constants"] for metrics in run.metrics] == [{"epoch": 1}] * 2
    assert run.statuses == ["collecting", "completed"]
    assert (Path(run.url) / "model" / "best_model.pt").is_file()


def test_labels_without_a_value_map_count_classes_from_the_largest_label(world: World, tmp_path: Path) -> None:
    for table in world.tables.values():
        table.value_map = {}
    _train(world, tmp_path, epochs="1")
    assert "Inferred 2 classes from label values" in world.status


def test_a_stop_marks_the_run_cancelled_and_keeps_nothing(world: World, tmp_path: Path) -> None:
    world.stop_after_batches = 1
    result = _train(world, tmp_path)

    run = world.run
    assert result == {"run_url": run.url, "final_metrics": {"best_val_acc": 0.0, "best_epoch": 0}}
    assert world.batches("train") == [(1, 1, 2)]
    assert "Training stopped at epoch 1/2" in world.status
    assert run.statuses == ["cancelled"]
    assert run.metrics == []
    assert not (Path(run.url) / "model").exists()
