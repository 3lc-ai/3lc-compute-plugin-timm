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

from conftest import PAGE_PARAMS, PLUGIN_DIR, ROOT, RUN, TRAIN, VAL, Trainer
from tlc_plugin_sdk.harness import PluginHarness
from tlc_plugin_sdk.job_context import JobContext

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
# What run_job adds to the parameters for the trainer, for FORM.
ADDED = {
    "_project_name": "Pets",
    "_project_root_url": ROOT,
    "_run_name": "first",
    "_task_type": "classification",
    "_image_column": "image",
    "_label_column": "label",
    "_model_name": "resnet18",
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


def _dispatched(form: dict[str, Any]) -> dict[str, Any]:
    """The run body today's page starts, as Compute dispatches it: stamped, and with the run's alias overrides
    at the top (the worker applies them around the job) and mirrored into the inline parameters."""
    params = {**form["params"], "_alias_overrides": ALIASES}
    body = {"config_id": form["id"], "project_name": form["project_name"], "project_config": {**form, "params": params}}
    return {**_stamped(body), "_alias_overrides": ALIASES}


def _of(events: list[dict[str, Any]], kind: str) -> list[dict[str, Any]]:
    return [event for event in events if event["event"] == kind]


def _progress(events: list[dict[str, Any]]) -> list[tuple[float, str]]:
    return [(event["percent"], event["label"]) for event in _of(events, "progress")]


def _custom(events: list[dict[str, Any]], name: str) -> list[dict[str, Any]]:
    return [event["payload"] for event in _of(events, "custom") if event["name"] == name]


def _logs(events: list[dict[str, Any]]) -> list[str]:
    return [event["message"] for event in _of(events, "log")]


def _status(message: str, status: str = "running") -> dict[str, Any]:
    return {"job_id": "job-1", "status": status, "message": message}


def test_todays_page_body_trains_on_its_tables(harness: PluginHarness, trainer: Trainer) -> None:
    events = harness.run_job(_dispatched(FORM))

    assert events[-1] == {"event": "done", "status": "completed", "job_id": "job-1"}
    (call,) = trainer.calls
    assert (call["mode"], call["tables"]) == ("train", {"train": TRAIN, "val": VAL})
    # The page's parameters as typed, the root Compute stamped into them, and what run_job adds; the alias
    # overrides mirrored into them are left out, and the worker's copy is in force while the trainer runs.
    assert call["params"] == {**FORM["params"], "project_root_url": ROOT, **ADDED}
    assert call["aliases"] == {"<DATA>": "/data/pets"}
    assert trainer.aliases == {}

    assert [event["run_url"] for event in _of(events, "result")] == [RUN]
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
    # The page's Job status card draws from these: each batch, each epoch's metrics, kept from one to the next.
    batch = {"phase": "train", "total_batches": 2}
    val = {"phase": "val", "batch": 1, "total_batches": 1, "batch_frac": 1.0}
    metrics = {"train_loss": 0.5, "val_loss": 0.6, "train_acc": 85.0, "lr": 0.001}
    shown = [(p["epoch"], p["total_epochs"], p["metrics"]) for p in _custom(events, "epoch_progress")]
    assert shown == [
        (1, 2, {**batch, "batch": 1, "batch_frac": 0.5}),
        (1, 2, {**batch, "batch": 2, "batch_frac": 1.0}),
        (1, 2, val),
        (1, 2, {**val, **metrics, "val_acc": 81.0}),
        (2, 2, {**metrics, "val_acc": 81.0, **batch, "batch": 1, "batch_frac": 0.5}),
        (2, 2, {**metrics, "val_acc": 81.0, **batch, "batch": 2, "batch_frac": 1.0}),
        (2, 2, {**metrics, "val_acc": 81.0, **val}),
        (2, 2, {**val, **metrics, "val_acc": 82.0}),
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
    assert (call["mode"], call["tables"]) == ("collect", {"train": TRAIN, "val": VAL})
    # Collect gets the training fields too: the page hides them in Collect mode, and still sends them.
    assert call["params"] == {**FORM["params"], "project_root_url": ROOT, **ADDED}
    assert [event["run_url"] for event in _of(events, "result")] == [RUN]
    assert _progress(events) == [(100.0, "Collecting metrics"), (100.0, "Done")]
    assert _custom(events, "epoch_progress") == []
    assert _custom(events, "job_status") == [
        _status("Collection started"),
        _status("Run name: first"),
        _status("Collecting per-sample metrics...", "collecting"),
        _status(f"Collection completed: {RUN}"),
    ]


def test_without_a_validation_table_the_trainer_gets_none(harness: PluginHarness, trainer: Trainer) -> None:
    for mode in ("train", "collect"):
        assert harness.run_job(_dispatched(_form(mode=mode, val_table_url="")))[-1]["event"] == "done"
    assert [call["tables"] for call in trainer.calls] == [{"train": TRAIN, "val": None}] * 2


def test_without_a_run_name_or_project_the_job_names_the_run_and_takes_the_tables_project(
    harness: PluginHarness, trainer: Trainer
) -> None:
    trainer.project = "Breeds"
    events = harness.run_job(_dispatched(_form(run_name="", project_name="")))

    (call,) = trainer.calls
    assert call["params"]["_project_name"] == "Breeds"
    assert call["params"]["_run_name"]
    assert f"Run name: {call['params']['_run_name']}" in _logs(events)


def test_a_typed_project_is_the_runs_whatever_the_tables(harness: PluginHarness, trainer: Trainer) -> None:
    trainer.project = "Breeds"
    harness.run_job(_dispatched(_form(project_name="Pets")))
    assert trainer.calls[0]["params"]["_project_name"] == "Pets"


def test_the_root_the_body_carries_is_the_runs_and_none_leaves_it_empty(
    harness: PluginHarness, trainer: Trainer
) -> None:
    body = _dispatched(FORM)
    harness.run_job(body)
    del body["project_root_url"]
    harness.run_job(body)
    # Without a stamped root the worker asks tlc, which cannot say here.
    assert [call["params"]["_project_root_url"] for call in trainer.calls] == [ROOT, ""]


def test_use_latest_runs_on_the_newest_revisions(harness: PluginHarness, trainer: Trainer) -> None:
    trainer.latest = {TRAIN: TRAIN + "-v2", VAL: VAL + "-v2"}
    assert harness.run_job(_dispatched(_form(use_latest=True)))[-1]["event"] == "done"
    assert trainer.calls[0]["tables"] == {"train": TRAIN + "-v2", "val": VAL + "-v2"}


def test_a_latest_revision_that_cannot_be_found_trains_on_the_given_tables(
    harness: PluginHarness, trainer: Trainer
) -> None:
    trainer.latest = {TRAIN: TRAIN + "-v2", VAL: FileNotFoundError("No revisions of val")}
    events = harness.run_job(_dispatched(_form(use_latest=True)))

    assert events[-1]["event"] == "done"
    assert "Warning: could not resolve .latest(): No revisions of val" in _logs(events)
    # The train table's newest revision was found before the validation table's failed, and is used.
    assert trainer.calls[0]["tables"] == {"train": TRAIN + "-v2", "val": VAL}


def test_a_0_2_6_body_trains_as_its_saved_config_says_and_stamps_its_last_run(
    harness: PluginHarness, trainer: Trainer
) -> None:
    # 0.2.6's page saved the config first, then started it.
    saved = harness.post("/configs", json_body=OLD_FORM).json()
    assert saved["id"] == OLD_ID
    events = harness.run_job(_stamped({"config_id": OLD_ID, "project_name": "Pets", "project_config": OLD_FORM}))

    assert events[-1] == {"event": "done", "status": "completed", "job_id": "job-1"}
    (call,) = trainer.calls
    assert call["tables"] == {"train": TRAIN, "val": None}
    params = dict(call["params"])
    # A run without a name gets a new one; the alias overrides the config kept are left out.
    assert params.pop("_run_name")
    expected = {**OLD_FORM["params"], "project_root_url": ROOT, **ADDED, "_model_name": "resnet50"}
    del expected["_alias_overrides"], expected["_run_name"]
    assert params == expected
    assert _progress(events)[-2:] == [(100.0, "Collecting metrics"), (100.0, "Done")]
    (listed,) = harness.get("/configs").json()
    assert (listed["id"], listed["name"]) == (OLD_ID, OLD_FORM["name"])
    assert listed["last_run"]


def test_a_0_2_4_body_trains_as_the_stored_config_says(harness: PluginHarness, trainer: Trainer) -> None:
    # 0.2.0-0.2.4's pages saved the config, then sent only its id: the job read it from the store.
    harness.post("/configs", json_body=OLD_FORM)
    events = harness.run_job(_stamped({"config_id": OLD_ID, "project_name": "Pets"}))

    assert events[-1] == {"event": "done", "status": "completed", "job_id": "job-1"}
    (call,) = trainer.calls
    assert (call["mode"], call["tables"]) == ("train", {"train": TRAIN, "val": None})
    assert call["params"]["epochs"] == "1"
    assert call["params"]["_model_name"] == "resnet50"
    assert "_alias_overrides" not in call["params"]
    assert harness.get("/configs").json()[0]["last_run"]


def test_a_body_whose_config_is_gone_or_missing_is_refused(harness: PluginHarness, trainer: Trainer) -> None:
    assert harness.run_job({"config_id": "gone"})[-1] == {
        "event": "error",
        "message": "Config not found",
        "job_id": "job-1",
    }
    assert harness.run_job({"project_name": "Pets"})[-1]["message"] == "project_config is required"
    assert harness.run_job({"config_id": "", "project_config": {}})[-1]["message"] == "project_config is required"
    assert trainer.calls == []


def test_a_failure_in_training_ends_the_job_with_its_exception_and_no_run(
    harness: PluginHarness, trainer: Trainer
) -> None:
    trainer.failure = RuntimeError("CUDA out of memory")
    events = harness.run_job(_dispatched(FORM))

    assert events[-1] == {"event": "error", "message": "RuntimeError: CUDA out of memory", "job_id": "job-1"}
    # The run is reported only when the trainer returns: a failed job has no Open.
    assert _of(events, "result") == []


def test_a_stopped_training_reports_its_run_and_says_it_was_cancelled(
    harness: PluginHarness, trainer: Trainer, tmp_path: Path
) -> None:
    # Run on run_job itself, stopped after the first batch as a person's Stop does: the harness cannot stop a
    # job at a chosen point.
    events: list[dict[str, Any]] = []
    cancel = threading.Event()
    trainer.between_batches = cancel.set
    body = _dispatched(FORM)
    harness.plugin.run_job(JobContext("job-1", body, tmp_path, sink=events.append, cancel_event=cancel))

    assert [event["run_url"] for event in _of(events, "result")] == [RUN]
    assert _progress(events) == [(25.0, "Epoch 1/2")]
    assert _custom(events, "job_status")[-2:] == [
        _status("Training stopped at epoch 1/2"),
        {"job_id": "job-1", "status": "cancelled", "message": "Job cancelled"},
    ]
