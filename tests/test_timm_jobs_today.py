# Copyright 2026 3LC Inc.
# SPDX-License-Identifier: Apache-2.0
"""Train and collect as a worker runs them: what the trainer is handed, the job's events, the refusals and the
preset's last use, for the body today's page sends and the bodies 0.2.6's and 0.2.0-0.2.4's pages sent."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("tlc_plugin_sdk.request")

from conftest import PAGE_PARAMS, PLUGIN_DIR, ROOT, RUN, TRAIN, VAL, Table, Trainer
from tlc_plugin_sdk.harness import PluginHarness
from tlc_plugin_sdk.job_context import JobContext
from tlc_plugin_sdk.request import validate_request

from tlc_plugin_timm.request import TimmRequest

ALIASES = {"enabled": True, "overrides": [{"token": "<DATA>", "path": "/data/pets"}]}
# Today's page: the form, with the preset's id and name while the form is unchanged from it.
FORM: dict[str, Any] = {
    "run_name": "first",
    "project_name": "Pets",
    "model_name": "resnet18",
    "mode": "train",
    "task_type": "classification",
    "train_table_url": TRAIN,
    "val_table_url": VAL,
    "use_latest": False,
    "image_column": "image",
    "label_column": "label",
    "params": {**PAGE_PARAMS, "epochs": "2"},
    "id": "",
    "name": "",
}
# 0.2.6's page saved the form as a config first, then sent it inline with the config's id. Its form had
# the config's name, and its parameters kept the alias overrides the page's card set.
OLD_ID = "6f1d8c1e-0d0f-4d55-9a4e-3f2b8b0a7c11"
OLD_FORM: dict[str, Any] = {
    "id": OLD_ID,
    "name": "2026-09-01 resnet50 classification",
    "run_name": "",
    "project_name": "Pets",
    "model_name": "resnet50",
    "mode": "train",
    "task_type": "classification",
    "train_table_url": TRAIN,
    "val_table_url": "",
    "use_latest": False,
    "image_column": "image",
    "label_column": "label",
    "params": {**PAGE_PARAMS, "epochs": "1", "_alias_overrides": ALIASES},
}
# What today's page's defaults are as the request's, besides FORM's tables, model, project and run name.
REQUESTED = {
    "epochs": 2,
    "batch": 32,
    "workers": 8,
    "imgsz": 224,
    "lr0": 0.001,
    "weight_decay": 0.0001,
    "optimizer": "adamw",
    "scheduler": "cosine",
    "warmup_epochs": 3,
    "auto_augment": "rand-m9-mstd0.5",
    "erasing": 0.0,
    "mixup_alpha": 0.0,
    "cutmix_alpha": 0.0,
    "hflip": True,
    "color_jitter": True,
    "image_embeddings_dim": 2,
    "image_embeddings_reducer": "umap",
    "image_embeddings_keep_full": False,
    "collection_epoch_start": None,
    "collection_epoch_interval": 1,
    "collect_loss": True,
    "sampling_weights": False,
    "exclude_zero_weight_training": False,
    "collection_val_only": False,
    "collection_disable": False,
    "copy_model_to_run": True,
    "pretrained_model_url": "",
}
TRAIN_ONLY = {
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
}


@pytest.fixture
def harness(trainer: Trainer, presets: Path) -> Any:
    with PluginHarness.from_manifest(PLUGIN_DIR, config_root=presets) as harnessed:
        yield harnessed


def _form(**changes: Any) -> dict[str, Any]:
    params = changes.pop("params", {})
    return {**FORM, **changes, "params": {**FORM["params"], **params}}


def _stamped(body: dict[str, Any]) -> dict[str, Any]:
    """A run body as Compute stamps it: the project root at the top, and in the inline parameters if any."""
    stamped = {**body, "project_root_url": ROOT}
    inline = body.get("project_config")
    if isinstance(inline, dict):
        stamped["project_config"] = {**inline, "params": {**inline.get("params", {}), "project_root_url": ROOT}}
    return stamped


def _sent(form: dict[str, Any]) -> dict[str, Any]:
    """The run body today's page starts with ``form``."""
    return {"config_id": form["id"], "project_name": form["project_name"], "project_config": form}


def _dispatched(form: dict[str, Any]) -> dict[str, Any]:
    """The run body today's page starts, as Compute dispatches it: stamped, and with the run's alias overrides
    at the top (the worker applies them around the job) and mirrored into the inline parameters."""
    body = _sent({**form, "params": {**form["params"], "_alias_overrides": ALIASES}})
    return {**_stamped(body), "_alias_overrides": ALIASES}


def _of(events: list[dict[str, Any]], kind: str) -> list[dict[str, Any]]:
    return [event for event in events if event["event"] == kind]


def _outputs(events: list[dict[str, Any]], name: str) -> list[Any]:
    return [event["value"] for event in _of(events, "output") if event["name"] == name]


def _progress(events: list[dict[str, Any]]) -> list[tuple[float, str]]:
    return [(event["percent"], event["label"]) for event in _of(events, "progress")]


def _custom(events: list[dict[str, Any]], name: str) -> list[dict[str, Any]]:
    return [event["payload"] for event in _of(events, "custom") if event["name"] == name]


def _logs(events: list[dict[str, Any]]) -> list[str]:
    return [event["message"] for event in _of(events, "log")]


def _status(message: str, status: str = "running") -> dict[str, Any]:
    return {"job_id": "job-1", "status": status, "message": message}


def _requested(call: dict[str, Any]) -> dict[str, Any]:
    """The request the trainer was handed, without the fields every test here sets alike."""
    return call["plan"].request.model_dump(exclude={"train_table_url", "val_table_url", "use_latest", "mode"})


def test_todays_page_body_trains_on_its_tables(harness: PluginHarness, trainer: Trainer) -> None:
    events = harness.run_job(_dispatched(FORM))

    assert events[-1] == {"event": "done", "status": "completed", "job_id": "job-1"}
    (call,) = trainer.calls
    plan = call["plan"]
    assert (call["mode"], plan.train.url, plan.val.url) == ("train", TRAIN, VAL)
    # The page's parameters as the request's fields, by their names; the root Compute stamped into them, the alias
    # overrides mirrored there and what the page detected are left out. The worker's alias overrides are in force
    # while the trainer runs.
    expected = {**REQUESTED, "model_name": "resnet18", "project": "Pets", "run": "first", "config_id": ""}
    assert _requested(call) == expected
    assert (plan.image_column, plan.label_column, plan.classes, plan.project) == (
        "image",
        "label",
        ["cat", "dog", "bird"],
        "Pets",
    )
    assert (call["run_name"], call["root_url"]) == ("first", ROOT)
    assert call["aliases"] == {"<DATA>": "/data/pets"}
    assert trainer.aliases == {}

    # The run is the job's result and its output as soon as it is made, and the job is named again after it.
    assert [event["run_url"] for event in _of(events, "result")] == [RUN]
    assert _outputs(events, "title") == ["first · resnet18", "run-1 · resnet18"]
    metrics = {"best_val_acc": 82.0, "best_epoch": 2, "train_loss": 0.5, "val_loss": 0.6}
    assert _outputs(events, "run") == [
        {"url": RUN, "name": "run-1", "metrics": {}},
        {"url": RUN, "name": "run-1", "metrics": metrics},
    ]
    (summary,) = _outputs(events, "summary")
    assert summary["message"] == (
        "Trained resnet18 on pets/train for 2 epochs: best validation accuracy 82.0% at epoch 2."
    )
    assert summary["details"]["run"] == "run-1"
    # The run records the request it ran, on the tables' revisions.
    (run,) = trainer.runs
    form = run.parameters["3LC/form"]
    assert (form["train_table_url"], form["val_table_url"], form["run"], form["epochs"]) == (TRAIN, VAL, "first", 2)
    assert "config_id" not in form

    # The bar follows the training batches; validation, which counts its own batches, holds it at the epoch's
    # end and says so.
    assert _progress(events) == [
        (25.0, "Epoch 1/2"),
        (50.0, "Epoch 1/2"),
        (50.0, "Epoch 1/2 · Validating"),
        (50.0, "Epoch 1/2"),
        (75.0, "Epoch 2/2"),
        (100.0, "Epoch 2/2"),
        (100.0, "Epoch 2/2 · Validating"),
        (100.0, "Epoch 2/2"),
        (100.0, "Collecting metrics"),
        (100.0, "Done"),
    ]
    # A metric card per metric of an epoch, in words, the last epoch's last.
    cards = [(event["label"], event["value"]) for event in _of(events, "metric")]
    assert cards[-5:] == [
        ("Training loss", 0.5),
        ("Validation loss", 0.6),
        ("Validation accuracy (%)", 82.0),
        ("Training accuracy (%)", 85.0),
        ("Learning rate", 0.001),
    ]
    assert len(cards) == 10
    # The page's Job status card draws from these: each batch, each epoch's metrics, kept from one to the next.
    batch = {"phase": "train", "total_batches": 2}
    val = {"phase": "val", "batch": 1, "total_batches": 1, "batch_frac": 1.0}
    reported = {"train_loss": 0.5, "val_loss": 0.6, "train_acc": 85.0, "lr": 0.001}
    shown = [(p["epoch"], p["total_epochs"], p["metrics"]) for p in _custom(events, "epoch_progress")]
    assert shown == [
        (1, 2, {**batch, "batch": 1, "batch_frac": 0.5}),
        (1, 2, {**batch, "batch": 2, "batch_frac": 1.0}),
        (1, 2, val),
        (1, 2, {**val, **reported, "val_acc": 81.0}),
        (2, 2, {**reported, "val_acc": 81.0, **batch, "batch": 1, "batch_frac": 0.5}),
        (2, 2, {**reported, "val_acc": 81.0, **batch, "batch": 2, "batch_frac": 1.0}),
        (2, 2, {**reported, "val_acc": 81.0, **val}),
        (2, 2, {**val, **reported, "val_acc": 82.0}),
    ]
    assert all(set(p["timing"]) >= {"elapsed_s"} for p in _custom(events, "epoch_progress"))
    assert _custom(events, "job_status") == [
        _status("Training started"),
        _status("Run name: first"),
        _status("Starting training..."),
        _status("Collecting per-sample metrics (epoch 2)...", "collecting"),
    ]
    assert _logs(events) == [
        "Applied 1 alias override(s)",
        "Run name: first",
        "Starting training...",
        "Collecting per-sample metrics (epoch 2)...",
    ]


def test_todays_page_body_collects_on_its_tables(harness: PluginHarness, trainer: Trainer) -> None:
    events = harness.run_job(_dispatched(_form(mode="collect")))

    assert events[-1] == {"event": "done", "status": "completed", "job_id": "job-1"}
    (call,) = trainer.calls
    assert (call["mode"], call["plan"].train.url, call["plan"].val.url) == ("collect", TRAIN, VAL)
    # The page hides the training fields in Collect mode and still sends them; the request leaves them out.
    defaults = TimmRequest.model_construct()
    assert {name: getattr(call["plan"].request, name) for name in TRAIN_ONLY} == {
        name: getattr(defaults, name) for name in TRAIN_ONLY
    }
    assert [event["run_url"] for event in _of(events, "result")] == [RUN]
    assert _outputs(events, "title") == ["first · resnet18 · Collect", "run-1 · resnet18 · Collect"]
    assert _progress(events) == [(100.0, "Collecting metrics"), (100.0, "Done")]
    assert _custom(events, "epoch_progress") == []
    assert _custom(events, "job_status") == [
        _status("Collection started"),
        _status("Run name: first"),
        _status("Collecting per-sample metrics...", "collecting"),
        _status(f"Collection completed: {RUN}"),
    ]
    (summary,) = _outputs(events, "summary")
    assert summary["message"] == "Collected 3LC metrics with resnet18 on pets/train and pets/val."
    # The run records what Collect used.
    assert not TRAIN_ONLY & set(trainer.runs[0].parameters["3LC/form"])


def test_without_a_validation_table_the_plan_has_none(harness: PluginHarness, trainer: Trainer) -> None:
    for mode in ("train", "collect"):
        assert harness.run_job(_dispatched(_form(mode=mode, val_table_url="")))[-1]["event"] == "done"
    assert [call["plan"].val for call in trainer.calls] == [None, None]


def test_without_a_run_name_or_project_the_job_names_the_run_and_takes_the_tables_project(
    harness: PluginHarness, trainer: Trainer
) -> None:
    trainer.project = "Breeds"
    # The Hub fills the empty top-level project with the tables' project.
    body = _dispatched(_form(run_name="", project_name=""))
    events = harness.run_job({**body, "project_name": "Breeds"})

    (call,) = trainer.calls
    assert call["plan"].project == "Breeds"
    assert call["run_name"]
    assert f"Run name: {call['run_name']}" in _logs(events)


def test_a_typed_project_is_the_runs_whatever_the_tables(harness: PluginHarness, trainer: Trainer) -> None:
    trainer.project = "Breeds"
    harness.run_job(_dispatched(_form(project_name="Pets")))
    assert trainer.calls[0]["plan"].project == "Pets"


def test_a_project_other_than_the_hosts_is_refused(harness: PluginHarness, trainer: Trainer) -> None:
    # The host names the project it authorized the job for; the form may not move the run elsewhere.
    events = harness.run_job({**_dispatched(_form(project_name="Breeds")), "project_name": "Pets"})
    assert events[-1]["message"] == (
        "project: This job may write only to the project Pets: leave project empty, or give Pets"
    )
    assert trainer.calls == []


def test_the_root_the_body_carries_is_the_runs_and_none_leaves_it_empty(
    harness: PluginHarness, trainer: Trainer
) -> None:
    body = _dispatched(FORM)
    harness.run_job(body)
    del body["project_root_url"]
    harness.run_job(body)
    # Without a stamped root the worker asks tlc, which cannot say here.
    assert [call["root_url"] for call in trainer.calls] == [ROOT, ""]


def test_use_latest_runs_on_the_newest_revisions(harness: PluginHarness, trainer: Trainer) -> None:
    trainer.latest = {TRAIN: TRAIN + "-v2", VAL: VAL + "-v2"}
    assert harness.run_job(_dispatched(_form(use_latest=True)))[-1]["event"] == "done"
    plan = trainer.calls[0]["plan"]
    assert (plan.train.url, plan.val.url) == (TRAIN + "-v2", VAL + "-v2")
    assert trainer.runs[0].parameters["3LC/form"]["use_latest"] is False


def test_a_latest_revision_that_cannot_be_found_is_refused_on_its_table(
    harness: PluginHarness, trainer: Trainer
) -> None:
    trainer.latest = {TRAIN: TRAIN + "-v2", VAL: FileNotFoundError("No revisions of val")}
    events = harness.run_job(_dispatched(_form(use_latest=True)))

    assert events[-1]["message"] == (
        "val_table_url: Its latest revision can't be found: turn off Use the latest table revision, or choose "
        "another table"
    )
    assert trainer.calls == []


def test_a_0_2_6_body_trains_as_its_saved_config_says_and_stamps_its_last_run(
    harness: PluginHarness, trainer: Trainer
) -> None:
    # 0.2.6's page saved the config first, then started it.
    saved = harness.post("/configs", json_body=OLD_FORM).json()
    assert saved["id"] == OLD_ID
    events = harness.run_job(_stamped({"config_id": OLD_ID, "project_name": "Pets", "project_config": OLD_FORM}))

    assert events[-1] == {"event": "done", "status": "completed", "job_id": "job-1"}
    (call,) = trainer.calls
    assert call["plan"].val is None
    # A run without a name gets a new one; the alias overrides the config kept are left out.
    assert call["run_name"]
    expected = {**REQUESTED, "epochs": 1, "model_name": "resnet50", "project": "Pets", "run": "", "config_id": OLD_ID}
    assert _requested(call) == expected
    # The job is named after the preset.
    assert _outputs(events, "title")[0] == f"{OLD_FORM['name']} · pets/train · resnet50"
    assert _progress(events)[-2:] == [(100.0, "Collecting metrics"), (100.0, "Done")]
    (listed,) = harness.get("/configs").json()
    assert (listed["id"], listed["name"]) == (OLD_ID, OLD_FORM["name"])
    assert listed["last_run"]


def test_a_0_2_4_body_naming_only_its_preset_is_refused(harness: PluginHarness, trainer: Trainer) -> None:
    # 0.2.0-0.2.4's pages saved the config, then sent only its id; the job reads no preset to run it.
    harness.post("/configs", json_body=OLD_FORM)
    events = harness.run_job(_stamped({"config_id": OLD_ID, "project_name": "Pets"}))

    assert events[-1] == {
        "event": "error",
        "message": "train_table_url: Field required\nmodel_name: Field required",
        "job_id": "job-1",
    }
    assert trainer.calls == []
    assert harness.get("/configs").json()[0]["last_run"] is None


def test_a_body_without_a_form_is_refused(harness: PluginHarness, trainer: Trainer) -> None:
    for body in ({"config_id": "gone"}, {"project_name": "Pets"}, {"config_id": "", "project_config": {}}):
        assert harness.run_job(body)[-1]["message"] == "train_table_url: Field required\nmodel_name: Field required"
    assert trainer.calls == []


def test_the_check_answers_the_pages_body_as_compute_asks_it_before_a_run(
    harness: PluginHarness, trainer: Trainer
) -> None:
    # Compute asks the worker's check with the body the page posted, before it stamps it.
    answer = harness.post("/check", json_body=_sent(FORM)).json()
    assert answer["ok"] is True
    assert answer["title"] == "first · resnet18"
    assert answer["facts"] == {
        "task": "Classification, 3 classes",
        "image column": "image",
        "label column": "label",
        "train rows": 48,
        "validation rows": 48,
        "model": "resnet18, 224px, timm's pretrained weights",
        "project": "Pets",
        "run": "first",
    }
    assert answer["page"] == {"class_names": ["cat", "dog", "bird"], "table_project": "Pets"}

    # Refusals, the model's and the plan's: Compute's /run answers 400 with these, one "field: message" per line,
    # as its detail.
    answer = harness.post("/check", json_body=_sent(_form(params={"batch_size": "600"}))).json()
    assert answer["ok"] is False
    assert answer["problems"] == [{"field": "batch", "message": "Input should be less than or equal to 512"}]
    trainer.tables[TRAIN] = Table(TRAIN, columns=["image"], classes=[])
    answer = harness.post("/check", json_body=_sent(FORM)).json()
    assert answer["problems"] == [
        {"field": "mode", "message": "Training needs a label column: choose Collect, or a table with labels"}
    ]


def test_a_failure_in_training_fails_the_job_in_words_and_keeps_its_run_linked(
    harness: PluginHarness, trainer: Trainer
) -> None:
    trainer.failure = RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB")
    events = harness.run_job(_dispatched(FORM))

    assert events[-1] == {
        "event": "error",
        "message": "Training ran out of memory: lower Batch or Image Size",
        "job_id": "job-1",
    }
    # The run was made before the failure: the job's card opens it.
    assert [event["run_url"] for event in _of(events, "result")] == [RUN]
    assert _outputs(events, "summary")[-1]["message"] == "Training failed before its first epoch ended."

    trainer.failure = ValueError("a tensor of the wrong shape")
    assert harness.run_job(_dispatched(FORM))[-1]["message"] == (
        "Training failed: try again, and see the Compute Service's log if it fails again"
    )


def test_a_stopped_training_reports_its_run_and_says_it_was_cancelled(
    harness: PluginHarness, trainer: Trainer, tmp_path: Path
) -> None:
    # Run on run_job itself, stopped after the first batch as a person's Stop does: the harness cannot stop a
    # job at a chosen point.
    events: list[dict[str, Any]] = []
    cancel = threading.Event()
    trainer.between_batches = cancel.set
    body = _dispatched(FORM)
    ctx = JobContext("job-1", body, tmp_path, sink=events.append, cancel_event=cancel)
    ctx.request = validate_request(TimmRequest, body)
    harness.plugin.run_job(ctx)

    assert [event["run_url"] for event in _of(events, "result")] == [RUN]
    assert _progress(events) == [(25.0, "Epoch 1/2")]
    assert _custom(events, "job_status")[-2:] == [
        _status("Training stopped at epoch 1/2"),
        {"job_id": "job-1", "status": "cancelled", "message": "Job cancelled"},
    ]
    assert _outputs(events, "summary")[-1]["message"] == "Training stopped before its first epoch ended."
    assert trainer.runs[0].statuses == ["cancelled"]
    assert "3LC/form" not in trainer.runs[0].parameters
