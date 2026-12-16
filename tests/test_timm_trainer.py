# Copyright 2026 3LC Inc.
# SPDX-License-Identifier: Apache-2.0
"""The trainer itself, with real torch and timm, on tables and a run faked at ``tlc``'s boundary.

CI installs the plugin without its ``[timm]`` extra, so this file is skipped there; it runs in a venv that has
torch and timm (``~/.venvs/timm-trainer``). ``tlc`` needs an API key to import, so the tables, the run, what
the trainer writes to it and the objects it reads through ``tlc.Url`` are fakes: a few small images in two classes,
a run in ``tmp_path``, and a bucket in memory.

The model is ``resnet18`` started from a checkpoint the test writes, never a download. Its classifier always
answers the first class, and the learning rate is zero unless a test says otherwise, so every epoch validates
alike: the best epoch is the first, which lets a test place it on or off a collection schedule. The plan is made
here as the check would make it for these tables: the trainer's part starts where the plan ends.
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
from tlc_plugin_sdk.job_context import JobFailed  # noqa: E402

from tlc_plugin_timm import trainer as timm_trainer  # noqa: E402
from tlc_plugin_timm.plan import Outcome, Plan  # noqa: E402
from tlc_plugin_timm.request import TimmRequest  # noqa: E402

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
    found: list[tuple[str, int]] = field(default_factory=list)
    stop_after_batches: int | None = None
    refuse_runs: bool = False
    # The objects ``tlc.Url`` reads that aren't local files, by their URLs.
    bucket: dict[str, bytes] = field(default_factory=dict)

    def url(self, value: Any) -> SimpleNamespace:
        """``tlc.Url``: a URL as it is, and what the bucket holds there."""

        def read_bytes() -> bytes:
            if str(value) not in self.bucket:
                raise FileNotFoundError(str(value))
            return self.bucket[str(value)]

        return SimpleNamespace(to_absolute=lambda: str(value), read_bytes=read_bytes)

    def init(self, **kwargs: Any) -> Run:
        self.inits.append(kwargs)
        if self.refuse_runs:
            msg = "The project root is not writable"
            raise PermissionError(msg)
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

        def on_run(run: Run) -> None:
            self.found.append((run.url, len(self.epochs)))

        return {
            "on_run": on_run,
            "on_epoch": on_epoch,
            "on_status": self.status.append,
            "is_cancelled": is_cancelled,
        }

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
        Url=made.url,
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


def _request(tmp_path: Path, **changes: Any) -> TimmRequest:
    """A request on small, fast settings: two epochs of batches of four, at 32px, without loader processes."""
    values: dict[str, Any] = {
        "train_table_url": TRAIN,
        "val_table_url": VAL,
        "model_name": "resnet18",
        "pretrained_model_url": _checkpoint(tmp_path),
        "epochs": 2,
        "batch": 4,
        "workers": 0,
        "imgsz": 32,
        "warmup_epochs": 1,
        "image_embeddings_dim": 0,
        **changes,
    }
    # The model refuses a rate of zero; the trainer runs any it is given.
    lr0 = values.pop("lr0", 0.0)
    return TimmRequest.model_validate(values).model_copy(update={"lr0": lr0})


def _plan(world: World, tmp_path: Path, **changes: Any) -> Plan:
    """The plan the check makes of the request for the world's tables: two classes from the value map."""
    request = _request(tmp_path, **changes)
    train = world.tables[TRAIN]
    classes = list(train.value_map.values())
    return Plan(
        request=request,
        train=train,
        val=world.tables[VAL] if request.val_table_url else None,
        image_column="image",
        label_column="label",
        classes=classes,
        num_classes=len(classes) or max(row["label"] for row in train.rows) + 1,
        model_size=224,
        weights="from the checkpoint",
        rows=len(train),
        project="Pets",
    )


def _train(world: World, tmp_path: Path, *, name: str = "first", root: str = "root", **changes: Any) -> Outcome:
    root_url = str(tmp_path / root) if root else ""
    return timm_trainer.train(_plan(world, tmp_path, **changes), name, root_url, world.callbacks())


def _collect(world: World, tmp_path: Path, *, name: str = "first", root: str = "root", **changes: Any) -> Outcome:
    plan = _plan(world, tmp_path, mode="collect", **changes)
    return timm_trainer.collect(plan, name, str(tmp_path / root) if root else "", world.callbacks())


PREDICTIONS = ["confidence", "loss", "predicted"]


def test_train_trains_collects_the_best_model_and_saves_it_to_the_run(world: World, tmp_path: Path) -> None:
    outcome = _train(world, tmp_path, image_embeddings_dim=2)

    assert world.inits == [
        {
            "project_name": "Pets",
            "root_url": str(tmp_path / "root"),
            "run_name": "first",
            "description": "timm resnet18 training",
        }
    ]
    run = world.run
    # The run is reported as soon as it is made, before the first epoch.
    assert world.found == [(run.url, 0)]
    assert outcome.run is run
    assert (outcome.metrics["best_val_acc"], outcome.metrics["best_epoch"]) == (50.0, 1)
    assert set(outcome.metrics) == {"best_val_acc", "best_epoch", "train_loss", "val_loss"}
    assert outcome.metrics["val_loss"] == world.ends()[-1]["val_loss"]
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
        "model_source": _request(tmp_path).pretrained_model_url,
    }
    assert "Restored best model from epoch 1 (val_acc=50.00%)" in world.status


def test_collect_runs_the_checkpoint_on_both_tables(world: World, tmp_path: Path) -> None:
    outcome = _collect(world, tmp_path)

    assert world.inits == [
        {
            "project_name": "Pets",
            "root_url": str(tmp_path / "root"),
            "run_name": "first",
            "description": "timm resnet18 collection",
        }
    ]
    run = world.run
    assert world.found == [(run.url, 0)]
    assert (outcome.run, outcome.metrics) == (run, {})
    assert world.epochs == []
    assert run.metrics == [
        {"table": TRAIN, "columns": PREDICTIONS, "rows": {8}, "schema": ["predicted"], "constants": None},
        {"table": VAL, "columns": PREDICTIONS, "rows": {4}, "schema": ["predicted"], "constants": None},
    ]
    assert run.statuses == ["collecting", "completed"]
    # Collect keeps no model in the run.
    assert not (Path(run.url) / "model").exists()


FITS = "set Model to the model it was trained as, or Pretrained Model URL to one that fits"


def test_collect_refuses_a_checkpoint_for_another_class_count(world: World, tmp_path: Path) -> None:
    # Training starts a new classifier for such a checkpoint; collection would have to predict with one never
    # trained, so the load fails, in the plugin's words, before any run is made. torch's words are the cause.
    checkpoint = _checkpoint(tmp_path, classes=5)
    with pytest.raises(JobFailed) as failed:
        _collect(world, tmp_path, pretrained_model_url=checkpoint)
    assert str(failed.value) == f"The checkpoint {checkpoint} doesn't fit resnet18 for 2 classes: {FITS}"
    assert "size mismatch for fc.weight" in str(failed.value.__cause__)
    assert world.inits == []


def test_a_checkpoint_of_another_architecture_fails_training_in_the_plugins_words(world: World, tmp_path: Path) -> None:
    # A resnet18 checkpoint with a stem of another shape, as another architecture's weights under the same names.
    state = timm.create_model("resnet18", pretrained=False, num_classes=2).state_dict()
    state["conv1.weight"] = torch.zeros(64, 3, 3, 3)
    checkpoint = tmp_path / "another.pt"
    torch.save(state, checkpoint)
    with pytest.raises(JobFailed) as failed:
        _train(world, tmp_path, pretrained_model_url=str(checkpoint))
    assert str(failed.value) == f"The checkpoint {checkpoint} doesn't fit resnet18: {FITS}"
    assert "size mismatch for conv1.weight" in str(failed.value.__cause__)
    assert world.inits == []


BUCKET_CHECKPOINT = "s3://models/pets/resnet18.pt"


def test_a_checkpoint_in_a_bucket_is_read_through_3lc(world: World, tmp_path: Path) -> None:
    # torch.load can't open a URL: the checkpoint is what 3LC reads there. Its classifier answers a third class no
    # row has, so every epoch validates at 0%: the weights are the bucket's.
    for table in world.tables.values():
        table.value_map = {**CLASSES, 2: "bird"}
    world.bucket[BUCKET_CHECKPOINT] = Path(_checkpoint(tmp_path, classes=3, answer=2)).read_bytes()
    _train(world, tmp_path, epochs=1, pretrained_model_url=BUCKET_CHECKPOINT)

    assert [f"Loading pretrained weights from: {BUCKET_CHECKPOINT}", "Loaded pretrained weights successfully"] == [
        line for line in world.status if "pretrained weights" in line
    ]
    assert [metrics["val_acc"] for metrics in world.ends()] == [0.0]
    assert world.run.statuses == ["collecting", "completed"]


def test_a_checkpoint_3lc_cannot_read_fails_the_job_in_the_plugins_words(world: World, tmp_path: Path) -> None:
    missing = "s3://models/pets/gone.pt"
    with pytest.raises(JobFailed) as failed:
        _collect(world, tmp_path, pretrained_model_url=missing)
    assert str(failed.value) == (
        f"The checkpoint {missing} can't be read: check Pretrained Model URL, and that this worker can read it"
    )
    assert world.inits == [], "before any run is made"


def test_a_run_that_cannot_be_made_fails_before_training(world: World, tmp_path: Path) -> None:
    # Training on without a run would keep nothing: no metrics, no model.
    world.refuse_runs = True
    with pytest.raises(PermissionError):
        _train(world, tmp_path)
    with pytest.raises(PermissionError):
        _collect(world, tmp_path)
    assert (world.epochs, world.found) == ([], [])


def test_a_run_without_a_root_or_a_name_leaves_them_to_tlc(world: World, tmp_path: Path) -> None:
    _train(world, tmp_path, epochs=1, name="", root="")
    _collect(world, tmp_path, name="", root="")
    assert [(init["root_url"], init["run_name"]) for init in world.inits] == [(None, None)] * 2


def test_without_an_image_size_the_models_own_is_used(world: World, tmp_path: Path) -> None:
    _train(world, tmp_path, epochs=1, imgsz=None)
    assert "Transforms: train=Compose, image_size=224" in world.status


def test_without_a_validation_table_train_validates_and_collects_on_the_training_table(
    world: World, tmp_path: Path
) -> None:
    _train(world, tmp_path, val_table_url="")

    assert "No validation table — using train table for validation." in world.status
    assert world.batches("val") == [(1, 1, 2), (1, 2, 2), (2, 1, 2), (2, 2, 2)]
    assert [metrics["table"] for metrics in world.run.metrics] == [TRAIN]


def test_val_only_collection_collects_on_the_validation_table(world: World, tmp_path: Path) -> None:
    _collect(world, tmp_path, collection_val_only=True, collect_loss=False)
    assert [(m["table"], m["columns"]) for m in world.run.metrics] == [(VAL, ["confidence", "predicted"])]


def test_periodic_collection_tags_each_pass_with_its_epoch(world: World, tmp_path: Path) -> None:
    # Every epoch from the second, but never the last: the pass after training collects the best model.
    _train(world, tmp_path, epochs=3, collection_epoch_start=2, collection_epoch_interval=1)

    assert [metrics["constants"] for metrics in world.run.metrics] == [{"epoch": 2}] * 2 + [{"epoch": 1}] * 2
    assert world.run.statuses == ["collecting", "completed"]


def test_a_run_whose_best_epoch_a_periodic_pass_collected_is_completed(world: World, tmp_path: Path) -> None:
    # Every epoch from the first but the last: the best epoch (the first) is collected while training, so the
    # pass after training is left out.
    _train(world, tmp_path, epochs=3, collection_epoch_start=1, collection_epoch_interval=1)

    assert [metrics["constants"] for metrics in world.run.metrics] == [{"epoch": 1}] * 2 + [{"epoch": 2}] * 2
    assert world.run.statuses == ["completed"]
    assert f"Run completed: {world.run.url}" in world.status


def test_disable_collection_still_makes_completes_and_keeps_the_run(world: World, tmp_path: Path) -> None:
    outcome = _train(world, tmp_path, collection_disable=True, collection_epoch_start=1)

    # Only the per-sample collection is left out: the run gets each epoch's metrics and the best model.
    assert len(world.inits) == 1
    run = world.run
    assert outcome.run is run
    assert run.metrics == []
    assert len(world.logged) == 2
    assert run.statuses == ["completed"]
    assert (Path(run.url) / "model" / "best_model.pt").is_file()


def test_plateau_warms_up_then_holds_the_rate_while_the_loss_has_not_stalled(world: World, tmp_path: Path) -> None:
    _train(world, tmp_path, epochs=3, lr0=0.001, warmup_epochs=2, scheduler="plateau")

    # Each epoch reports the rate the next one trains at: the warmup's ramp from a tenth, then the full rate.
    assert [metrics["lr"] for metrics in world.ends()] == [0.00055, 0.001, 0.001]


def test_plateau_cuts_the_rate_once_the_validation_loss_stalls() -> None:
    optimizer = torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=0.1)
    scheduler = timm_trainer._create_scheduler(optimizer, "plateau", epochs=30, warmup_epochs=0)

    # The first loss is the best so far; the rate holds while no epoch beats it for the patience's epochs.
    for _ in range(1 + timm_trainer.PLATEAU_PATIENCE):
        scheduler.step(1.0)
    assert optimizer.param_groups[0]["lr"] == 0.1
    scheduler.step(1.0)
    assert optimizer.param_groups[0]["lr"] == pytest.approx(0.1 * timm_trainer.PLATEAU_FACTOR)


def test_trivialaugment_trains_with_torchvisions_policy(world: World, tmp_path: Path) -> None:
    outcome = _train(world, tmp_path, epochs=1, auto_augment="trivialaugment")

    assert (outcome.metrics["best_val_acc"], outcome.metrics["best_epoch"]) == (50.0, 1)
    assert world.run.statuses == ["collecting", "completed"]
    # The training view's transform (the training table's second view, after the one without augmentation): the
    # crop and flip, the policy, then the tensor steps.
    stages = world.tables[TRAIN].views[1].transform.transform.transforms
    assert [type(stage).__name__ for stage in stages] == ["Compose", "TrivialAugmentWide", "Compose"]


def test_a_checkpoint_for_another_class_count_trains_a_new_classifier(world: World, tmp_path: Path) -> None:
    _train(world, tmp_path, epochs=1, pretrained_model_url=_checkpoint(tmp_path, classes=5))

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
    outcome = _train(world, tmp_path, pretrained_model_url=_checkpoint(tmp_path, classes=3, answer=2))

    run = world.run
    assert [metrics["val_acc"] for metrics in world.ends()] == [0.0, 0.0]
    assert (outcome.metrics["best_val_acc"], outcome.metrics["best_epoch"]) == (0.0, 1)
    assert "Restored best model from epoch 1 (val_acc=0.00%)" in world.status
    assert [metrics["constants"] for metrics in run.metrics] == [{"epoch": 1}] * 2
    assert run.statuses == ["collecting", "completed"]
    assert (Path(run.url) / "model" / "best_model.pt").is_file()


def test_classes_the_plan_counted_from_the_label_values_train_as_from_a_value_map(world: World, tmp_path: Path) -> None:
    for table in world.tables.values():
        table.value_map = {}
    outcome = _train(world, tmp_path, epochs=1)
    assert (outcome.metrics["best_val_acc"], outcome.metrics["best_epoch"]) == (50.0, 1)


def test_a_stop_marks_the_run_cancelled_and_keeps_nothing(world: World, tmp_path: Path) -> None:
    world.stop_after_batches = 1
    outcome = _train(world, tmp_path)

    run = world.run
    assert (outcome.run, outcome.metrics) == (run, {})
    assert world.batches("train") == [(1, 1, 2)]
    assert "Training stopped at epoch 1/2" in world.status
    assert run.statuses == ["cancelled"]
    assert run.metrics == []
    assert not (Path(run.url) / "model").exists()
