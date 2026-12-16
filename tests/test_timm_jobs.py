# Copyright 2026 3LC Inc.
# SPDX-License-Identifier: Apache-2.0
"""Train and collect as a worker runs them: what the trainer is handed, the job's events, the refusals and the
preset's last use, for the body the page sends, and the bodies 0.2.6's and 0.2.0-0.2.4's pages sent, which are
refused."""

from __future__ import annotations

import logging
import math
import threading
from pathlib import Path
from typing import Any

import pytest
from conftest import PARAMS_0_2_6, PLUGIN_DIR, ROOT, RUN, TRAIN, TRAIN_ONLY, VAL, Table, Trainer, page_body
from tlc_plugin_sdk.harness import PluginHarness
from tlc_plugin_sdk.job_context import JobContext, JobFailed
from tlc_plugin_sdk.request import validate_request

from tlc_plugin_timm.request import NO_MODEL, TimmRequest

ALIASES = {"enabled": True, "overrides": [{"token": "<DATA>", "path": "/data/pets"}]}
# The page's body for these tests: both tables, two epochs and a run name.
FORM: dict[str, Any] = page_body(val_table_url=VAL, epochs=2, run="first", title="first · resnet18")
# 0.2.6's page saved the form as a preset first, then sent it inline with the preset's id. Its form had the preset's
# name, and its parameters kept the alias overrides the page's card set.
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
    "params": {**PARAMS_0_2_6, "epochs": "1", "_alias_overrides": ALIASES},
}
# The request's fields the page's defaults give, besides FORM's tables, model, project, run name and preset.
REQUESTED = {
    "epochs": 2,
    "batch": 32,
    "workers": 8,
    "imgsz": None,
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


@pytest.fixture
def harness(trainer: Trainer, presets: Path) -> Any:
    with PluginHarness.from_manifest(PLUGIN_DIR, config_root=presets) as harnessed:
        yield harnessed


def _form(**changes: Any) -> dict[str, Any]:
    return page_body(**{**FORM, **changes})


def _dispatched(body: dict[str, Any]) -> dict[str, Any]:
    """The run body the page starts, as Compute dispatches it: the project root stamped, and the run's alias
    overrides, which the worker applies around the job."""
    return {**body, "project_root_url": ROOT, "_alias_overrides": ALIASES}


def _of(events: list[dict[str, Any]], kind: str) -> list[dict[str, Any]]:
    return [event for event in events if event["event"] == kind]


def _outputs(events: list[dict[str, Any]], name: str) -> list[Any]:
    return [event["value"] for event in _of(events, "output") if event["name"] == name]


def _progress(events: list[dict[str, Any]]) -> list[tuple[float, str]]:
    return [(event["percent"], event["label"]) for event in _of(events, "progress")]


def _logs(events: list[dict[str, Any]]) -> list[str]:
    return [event["message"] for event in _of(events, "log")]


def _requested(call: dict[str, Any]) -> dict[str, Any]:
    """The request the trainer was handed, without the fields every test here sets alike."""
    return call["plan"].request.model_dump(exclude={"train_table_url", "val_table_url", "use_latest", "mode"})


def test_the_page_s_body_trains_on_its_tables(harness: PluginHarness, trainer: Trainer) -> None:
    events = harness.run_job(_dispatched(FORM))

    assert events[-1] == {"event": "done", "status": "completed", "job_id": "job-1"}
    (call,) = trainer.calls
    plan = call["plan"]
    assert (call["mode"], plan.train.url, plan.val.url) == ("train", TRAIN, VAL)
    # The page's fields are the request's; the host's keys are left out. The worker's alias overrides are in force
    # while the trainer runs.
    expected = {**REQUESTED, "model_name": "resnet18", "project": "", "run": "first", "config_id": ""}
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
    # The job list draws the job from these alone: the job sends nothing of its own.
    assert _of(events, "custom") == []
    assert _logs(events) == [
        "Applied 1 alias override(s)",
        "Run name: first",
        "Starting training...",
        "Collecting per-sample metrics (epoch 2)...",
    ]


def test_the_page_s_body_collects_on_its_tables(harness: PluginHarness, trainer: Trainer) -> None:
    events = harness.run_job(_dispatched(_form(mode="collect", title="first · resnet18 · Collect")))

    assert events[-1] == {"event": "done", "status": "completed", "job_id": "job-1"}
    (call,) = trainer.calls
    assert (call["mode"], call["plan"].train.url, call["plan"].val.url) == ("collect", TRAIN, VAL)
    assert [event["run_url"] for event in _of(events, "result")] == [RUN]
    assert _outputs(events, "title") == ["first · resnet18 · Collect", "run-1 · resnet18 · Collect"]
    assert _progress(events) == [(100.0, "Collecting metrics"), (100.0, "Done")]
    assert _of(events, "custom") == []
    assert _logs(events) == [
        "Applied 1 alias override(s)",
        "Run name: first",
        "Collecting per-sample metrics...",
        f"Collection completed: {RUN}",
    ]
    (summary,) = _outputs(events, "summary")
    assert summary["message"] == "Collected 3LC metrics with resnet18 on pets/train and pets/val."
    # The run records what Collect used.
    assert not TRAIN_ONLY & set(trainer.runs[0].parameters["3LC/form"])

    # The page leaves the training fields out in Collect mode; sent anyway, the request drops them.
    assert harness.run_job(_dispatched({**FORM, "mode": "collect", "epochs": 7}))[-1]["event"] == "done"
    defaults = TimmRequest.model_construct()
    for call in trainer.calls:
        assert {name: getattr(call["plan"].request, name) for name in TRAIN_ONLY} == {
            name: getattr(defaults, name) for name in TRAIN_ONLY
        }


def test_without_a_validation_table_the_plan_has_none(harness: PluginHarness, trainer: Trainer) -> None:
    for mode in ("train", "collect"):
        assert harness.run_job(_dispatched(_form(mode=mode, val_table_url="")))[-1]["event"] == "done"
    assert [call["plan"].val for call in trainer.calls] == [None, None]


def test_without_a_run_name_or_project_the_job_names_the_run_and_takes_the_tables_project(
    harness: PluginHarness, trainer: Trainer
) -> None:
    trainer.project = "Breeds"
    # The page copies the tables' project into the host's, as the check names it.
    events = harness.run_job(_dispatched(_form(run="", project="", project_name="Breeds")))

    (call,) = trainer.calls
    assert call["plan"].project == "Breeds"
    assert call["run_name"]
    assert f"Run name: {call['run_name']}" in _logs(events)


def test_a_typed_project_is_the_runs_whatever_the_tables(harness: PluginHarness, trainer: Trainer) -> None:
    trainer.project = "Breeds"
    harness.run_job(_dispatched(_form(project="Pets")))
    assert trainer.calls[0]["plan"].project == "Pets"


def test_a_project_other_than_the_hosts_is_refused(harness: PluginHarness, trainer: Trainer) -> None:
    # The host names the project it authorized the job for; the form may not move the run elsewhere.
    events = harness.run_job(_dispatched(_form(project="Breeds", project_name="Pets")))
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


def test_a_0_2_6_body_is_refused_and_its_preset_stays_as_it_was(harness: PluginHarness, trainer: Trainer) -> None:
    # 0.2.6's page saved the preset first, then started it with the form nested: a job it queued fails, to be
    # started again from the page.
    saved = harness.post("/configs", json_body=OLD_FORM).json()
    assert saved["id"] == OLD_ID
    body = {"config_id": OLD_ID, "project_name": "Pets", "project_config": OLD_FORM, "project_root_url": ROOT}
    events = harness.run_job(body)

    assert events[-1] == {
        "event": "error",
        "message": "This page is from an earlier version of timm: reload it",
        "job_id": "job-1",
    }
    assert trainer.calls == []
    (listed,) = harness.get("/configs").json()
    assert (listed["id"], listed["name"], listed["model_name"], listed["epochs"]) == (
        OLD_ID,
        OLD_FORM["name"],
        "resnet50",
        "1",
    )
    assert listed["last_run"] is None


def test_a_0_2_4_body_naming_only_its_preset_is_refused(harness: PluginHarness, trainer: Trainer) -> None:
    # 0.2.0-0.2.4's pages saved the config, then sent only its id; the job reads no preset to run it.
    harness.post("/configs", json_body=OLD_FORM)
    events = harness.run_job({"config_id": OLD_ID, "project_name": "Pets", "project_root_url": ROOT})

    assert events[-1] == {
        "event": "error",
        "message": "train_table_url: Field required",
        "job_id": "job-1",
    }
    assert trainer.calls == []
    assert harness.get("/configs").json()[0]["last_run"] is None


def test_a_body_without_a_form_is_refused(harness: PluginHarness, trainer: Trainer) -> None:
    for body in ({"config_id": "gone"}, {"project_name": "Pets"}, {"config_id": "", "title": "x"}):
        assert harness.run_job(body)[-1]["message"] == "train_table_url: Field required"
    assert trainer.calls == []


def test_the_check_answers_the_pages_body_as_compute_asks_it_before_a_run(
    harness: PluginHarness, trainer: Trainer
) -> None:
    # Compute asks the worker's check with the body the page posted, before it stamps it.
    answer = harness.post("/check", json_body=FORM).json()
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

    # The model as it trains: at Image Size when it is given, else at its own size.
    answer = harness.post("/check", json_body=_form(imgsz=64)).json()
    assert answer["facts"]["model"] == "resnet18, 64px, timm's pretrained weights"

    # Refusals, the model's and the plan's: Compute's /run answers 400 with these, one "field: message" per line,
    # as its detail.
    answer = harness.post("/check", json_body=_form(batch=600)).json()
    assert answer["ok"] is False
    assert answer["problems"] == [{"field": "batch", "message": "Input should be less than or equal to 512"}]
    trainer.tables[TRAIN] = Table(TRAIN, columns=["image"], classes=[])
    answer = harness.post("/check", json_body=FORM).json()
    assert answer["problems"] == [
        {"field": "mode", "message": "Training needs a label column: choose Collect, or a table with labels"}
    ]


def test_without_a_model_the_check_finds_the_tables_and_a_start_is_refused(
    harness: PluginHarness, trainer: Trainer
) -> None:
    # The page asks the check once a table is chosen, as it opens from a table's action, before a model is picked.
    answer = harness.post("/check", json_body=_form(model_name="", title="")).json()
    assert answer == {
        "ok": False,
        "problems": [{"field": "model_name", "message": NO_MODEL}],
        "facts": {
            "task": "Classification, 3 classes",
            "image column": "image",
            "label column": "label",
            "train rows": 48,
            "validation rows": 48,
            "project": "Pets",
            "run": "first",
        },
        "page": {"class_names": ["cat", "dog", "bird"], "table_project": "Pets"},
    }
    # What else the check refuses is said beside it.
    trainer.tables[TRAIN] = Table(TRAIN, columns=["image"], classes=[])
    answer = harness.post("/check", json_body=_form(model_name="")).json()
    assert answer["problems"] == [
        {"field": "mode", "message": "Training needs a label column: choose Collect, or a table with labels"},
        {"field": "model_name", "message": NO_MODEL},
    ]

    events = harness.run_job(_dispatched(_form(model_name="", mode="collect")))
    assert events[-1] == {"event": "error", "message": f"model_name: {NO_MODEL}", "job_id": "job-1"}
    assert trainer.calls == []


def test_a_failure_in_training_fails_the_job_in_words_and_keeps_its_run_linked(
    harness: PluginHarness, trainer: Trainer
) -> None:
    trainer.failure = RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB")
    events = harness.run_job(_dispatched(FORM))

    assert events[-1] == {
        "event": "error",
        "message": "Training ran out of memory: lower Batch Size or Image Size",
        "job_id": "job-1",
    }
    # The run was made before the failure: the job's card opens it.
    assert [event["run_url"] for event in _of(events, "result")] == [RUN]
    assert _outputs(events, "summary")[-1]["message"] == "Training failed before its first epoch ended."

    trainer.failure = ValueError("a tensor of the wrong shape")
    assert harness.run_job(_dispatched(FORM))[-1]["message"] == (
        "Training failed: try again, and see the Compute Service's log if it fails again"
    )

    # A failure the trainer words itself is said as it words it.
    unreadable = "The checkpoint s3://models/gone.pt can't be read: check Pretrained Model URL"
    trainer.failure = JobFailed(unreadable)
    assert harness.run_job(_dispatched(FORM))[-1]["message"] == unreadable


def test_a_failure_carries_the_error_it_was_worded_from(
    harness: PluginHarness, trainer: Trainer, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    # The worker can say that error's first line among the job's log lines, where the sentence may only say to try
    # again.
    def failed_with(failure: Exception) -> JobFailed:
        trainer.failure = failure
        body = _dispatched(FORM)
        ctx = JobContext("job-1", body, tmp_path, sink=lambda event: None, cancel_event=threading.Event())
        ctx.request = validate_request(TimmRequest, body)
        with pytest.raises(JobFailed) as failed:
            harness.plugin.run_job(ctx)
        return failed.value

    caplog.set_level(logging.DEBUG)
    error = ValueError("a tensor of the wrong shape")
    failed = failed_with(error)
    assert str(failed) == "Training failed: try again, and see the Compute Service's log if it fails again"
    assert (failed.__context__, failed.__suppress_context__) == (error, False)
    # The worker logs that error's traceback with the failure; the plugin logs none of its own.
    assert not [record for record in caplog.records if record.name.startswith("tlc_plugin_timm") and record.exc_info]

    # The trainer's own sentence fails the job as it raised it, with its cause.
    mismatch = RuntimeError("Error(s) in loading state_dict for ResNet")
    worded = JobFailed("The checkpoint /models/other.pt doesn't fit resnet18: set Model to the model it was trained as")
    worded.__cause__ = mismatch
    assert failed_with(worded) is worded


def test_a_training_whose_losses_diverged_ends_with_its_run_and_the_metrics_that_are_numbers(
    harness: PluginHarness, trainer: Trainer
) -> None:
    # It trained to the end and kept its best model; JSON has no NaN or infinity, so the losses are left out of the
    # run the job answers with and of its metric cards.
    trainer.losses = (math.nan, math.inf)
    events = harness.run_job(_dispatched(FORM))

    assert events[-1] == {"event": "done", "status": "completed", "job_id": "job-1"}
    assert _outputs(events, "run")[-1] == {
        "url": RUN,
        "name": "run-1",
        "metrics": {"best_val_acc": 82.0, "best_epoch": 2},
    }
    assert {event["label"] for event in _of(events, "metric")} == {
        "Validation accuracy (%)",
        "Training accuracy (%)",
        "Learning rate",
    }
    assert _outputs(events, "summary")[-1]["message"] == (
        "Trained resnet18 on pets/train for 2 epochs: best validation accuracy 82.0% at epoch 2."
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
    assert _logs(events)[-1] == "Training stopped at epoch 1/2"
    assert _of(events, "custom") == []
    assert _outputs(events, "summary")[-1]["message"] == "Training stopped before its first epoch ended."
    assert trainer.runs[0].statuses == ["cancelled"]
    assert "3LC/form" not in trainer.runs[0].parameters
