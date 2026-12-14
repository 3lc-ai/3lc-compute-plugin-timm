# Copyright 2026 3LC Inc.
# SPDX-License-Identifier: Apache-2.0
"""What a request plans before anything runs: the facts the check answers, and each request it refuses, on the
field the refusal is about."""

from __future__ import annotations

import sys
from typing import Any

import pytest

pytest.importorskip("tlc_plugin_sdk.request")

from conftest import TRAIN, VAL, Table, Trainer
from tlc_plugin_sdk.request import RequestProblems

from tlc_plugin_timm.plan import Plan, plan_training
from tlc_plugin_timm.request import TimmRequest


def _plan(host_project: str = "", **values: Any) -> Plan:
    request = TimmRequest(**{"train_table_url": TRAIN, "model_name": "resnet18", **values})
    return plan_training(request, host_project)


def _refusal(host_project: str = "", **values: Any) -> tuple[str, str]:
    """The field a refused request's one problem is about, and its sentence."""
    with pytest.raises(RequestProblems) as refused:
        _plan(host_project, **values)
    [problem] = refused.value.problems
    return problem["field"], problem["message"]


def test_the_check_names_the_task_columns_rows_model_project_and_run(trainer: Trainer) -> None:
    checked = _plan(val_table_url=VAL).checked()
    assert checked.facts == {
        "task": "Classification, 3 classes",
        "image column": "image",
        "label column": "label",
        "train rows": 48,
        "validation rows": 48,
        "model": "resnet18, 224px, timm's pretrained weights",
        "project": "Pets",
        "run": "a new name",
    }
    assert checked.page == {"class_names": ["cat", "dog", "bird"], "table_project": "Pets"}
    facts = _plan(run="first", pretrained_model_url="/models/pets/best.pt").facts()
    assert (facts["validation rows"], facts["run"]) == ("the training table", "first")
    assert facts["model"] == "resnet18, 224px, from best.pt"


def test_a_table_that_can_t_be_opened_is_refused_on_its_field(trainer: Trainer) -> None:
    sentence = "The table can't be opened: choose a table that exists"
    assert _refusal(train_table_url=f"{TRAIN}-gone") == ("train_table_url", sentence)
    assert _refusal(val_table_url=f"{VAL}-gone") == ("val_table_url", sentence)


def test_the_latest_revisions_are_planned_with_use_latest(trainer: Trainer) -> None:
    trainer.latest = {TRAIN: f"{TRAIN}_0002", VAL: f"{VAL}_0003"}
    plan = _plan(val_table_url=VAL, use_latest=True)
    assert (plan.train.url, plan.val.url) == (f"{TRAIN}_0002", f"{VAL}_0003")
    assert _plan(val_table_url=VAL).train.url == TRAIN


def test_a_table_without_images_is_refused(trainer: Trainer) -> None:
    trainer.tables[TRAIN] = Table(TRAIN, columns=["label"])
    assert _refusal() == ("train_table_url", "The table has no image column: choose a table of images")


def test_a_table_without_labels_collects_and_doesn_t_train(trainer: Trainer) -> None:
    trainer.tables[TRAIN] = Table(TRAIN, columns=["image"])
    assert _refusal() == ("mode", "Training needs a label column: choose Collect, or a table with labels")
    facts = _plan(mode="collect").facts()
    assert (facts["task"], facts["label column"]) == ("No labels: Collect only", "none")


def test_labels_without_names_are_counted_from_their_values(trainer: Trainer) -> None:
    trainer.tables[TRAIN] = Table(TRAIN, classes=[], labels=[0, 4] * 24)
    plan = _plan()
    assert (plan.num_classes, plan.classes) == (5, [])
    assert plan.facts()["task"] == "Classification, 5 classes, from the label values"
    trainer.tables[TRAIN] = Table(TRAIN, classes=[], labels=["cat", "dog"] * 24)
    sentence = "Its labels can't be read as class numbers: choose a table whose labels are"
    assert _refusal() == ("train_table_url", sentence)


def test_a_validation_table_needs_the_training_table_s_columns(trainer: Trainer) -> None:
    trainer.tables[VAL] = Table(VAL, columns=["image"])
    sentence = "It lacks the training table's column label: choose a table with them"
    assert _refusal(val_table_url=VAL) == ("val_table_url", sentence)
    trainer.tables[VAL] = Table(VAL, columns=["path"])
    sentence = "It lacks the training table's columns image and label: choose a table with them"
    assert _refusal(val_table_url=VAL) == ("val_table_url", sentence)


def test_a_model_timm_doesn_t_know_is_refused_and_one_from_elsewhere_isn_t(trainer: Trainer) -> None:
    sentence = "timm has no model of this name: pick one from the list, or name a Hugging Face Hub model (hf-hub:…)"
    assert _refusal(model_name="resnet19") == ("model_name", sentence)
    assert _refusal(model_name="resnet18.nope") == (
        "model_name",
        "resnet18 has no pretrained weights tagged nope: pick one from the list",
    )
    plan = _plan(model_name="hf-hub:someone/pets-resnet")
    assert (plan.model_size, plan.facts()["model"]) == (None, "hf-hub:someone/pets-resnet, its own weights")
    assert _plan(model_name="resnet18.a1_in1k").model_size == 224


def test_a_model_without_weights_starts_at_random(trainer: Trainer) -> None:
    facts = _plan(model_name="botnet50ts_256").facts()
    assert facts["model"] == "botnet50ts_256, 256px, no pretrained weights: random start"


def test_an_image_size_a_model_doesn_t_take_is_refused(trainer: Trainer) -> None:
    sentence = "vit_small_patch16_384 takes 384px images only: leave Image Size empty, or give 384"
    assert _refusal(model_name="vit_small_patch16_384", imgsz=224) == ("imgsz", sentence)
    assert _plan(model_name="vit_small_patch16_384", imgsz=384).model_size == 384
    assert _plan(model_name="vit_small_patch16_384").model_size == 384
    assert _plan(imgsz=256).model_size == 224


def test_training_needs_a_batch_of_rows(trainer: Trainer) -> None:
    sentence = "The training table has 48 rows to train on, fewer than one batch: lower Batch Size to 48 or less"
    assert _refusal(batch=49) == ("batch", sentence)
    assert _plan(batch=48).rows == 48
    # A collection runs over every row in batches of any size.
    assert _plan(mode="collect", batch=64).rows == 48
    trainer.tables[TRAIN] = Table(TRAIN, labels=[])
    assert _refusal() == ("train_table_url", "The table has no rows: choose another table")


def test_exclude_zero_trains_on_the_rows_of_weight_above_zero(trainer: Trainer) -> None:
    trainer.tables[TRAIN] = Table(TRAIN, weights=[0.0, 1.0, 0.5] * 16)
    assert _plan(exclude_zero_weight_training=True, batch=8).rows == 32
    assert _plan(batch=8).rows == 48
    assert _refusal(exclude_zero_weight_training=True, batch=40)[0] == "batch"
    trainer.tables[TRAIN] = Table(TRAIN, weights=[0.0] * 48)
    sentence = "Every row has sample weight 0: turn off Exclude Zero (Train), or choose another table"
    assert _refusal(exclude_zero_weight_training=True) == ("exclude_zero_weight_training", sentence)
    # A table without a weight column trains on every row.
    trainer.tables[TRAIN] = Table(TRAIN)
    assert _plan(exclude_zero_weight_training=True).rows == 48


def test_the_run_goes_into_the_host_s_project_and_no_other(trainer: Trainer) -> None:
    sentence = "This job may write only to the project Pets: leave project empty, or give Pets"
    assert _refusal("Pets", project="Birds") == ("project", sentence)
    assert _plan("Pets", project="Pets").project == "Pets"
    assert _plan("Pets").project == "Pets"
    assert _plan(project="Birds").project == "Birds"
    trainer.project = "Animals"
    assert _plan("Pets").project == "Animals"
    trainer.project = ""
    assert _plan("Pets").project == "Pets"
    assert "project" not in _plan().facts()


def test_a_worker_without_timm_refuses_every_request(trainer: Trainer, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "timm", None)
    sentence = (
        "timm can't be loaded on this worker: install the plugin with its timm extra, and see the Compute Service's log"
    )
    assert _refusal() == ("", sentence)
