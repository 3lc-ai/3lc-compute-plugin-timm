# Copyright 2026 3LC Inc.
# SPDX-License-Identifier: Apache-2.0
"""A preset's id names a file in the plugin's preset store and nowhere else: the save route, and a job that reads
a preset or stamps its last run, take no other id."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("tlc_plugin_sdk.request")

from conftest import PAGE_PARAMS, PLUGIN_DIR, TRAIN, Trainer
from tlc_plugin_sdk.harness import PluginHarness

# Another plugin's preset beside timm's store, which an id with "../" would name.
FOREIGN = "../huggingface/abc"
FOREIGN_FILE = {"id": "abc", "name": "Theirs", "model_name": "bert", "train_table_url": TRAIN, "token": "secret"}
FORM: dict[str, Any] = {
    "name": "Mine",
    "model_name": "resnet18",
    "mode": "train",
    "train_table_url": TRAIN,
    "params": {**PAGE_PARAMS, "epochs": "1"},
}


@pytest.fixture
def harness(trainer: Trainer, presets: Path) -> Any:
    with PluginHarness.from_manifest(PLUGIN_DIR, config_root=presets) as harnessed:
        yield harnessed


@pytest.fixture
def foreign(presets: Path) -> Path:
    path = presets / "huggingface" / "abc.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(FOREIGN_FILE))
    return path


def test_the_save_route_refuses_an_id_that_names_a_file_outside_the_store(
    harness: PluginHarness, presets: Path
) -> None:
    response = harness.post("/configs", json_body={**FORM, "id": "../../escaped"})

    assert response.status_code == 400
    assert response.json()["detail"] == "A preset's id is letters, digits, '_' and '-'"
    assert not (presets.parent / "escaped.json").exists()
    # An empty id is a new preset, and a preset's own id saves it again.
    saved = harness.post("/configs", json_body={**FORM, "id": ""}).json()
    assert harness.post("/configs", json_body={**FORM, "id": saved["id"], "name": "Renamed"}).status_code == 200
    assert [config["name"] for config in harness.get("/configs").json()] == ["Renamed"]


def test_a_job_reads_no_preset_outside_the_store(harness: PluginHarness, trainer: Trainer, foreign: Path) -> None:
    events = harness.run_job({"config_id": FOREIGN, "project_name": "Pets"})

    assert events[-1] == {"event": "error", "message": "Config not found", "job_id": "job-1"}
    assert trainer.calls == []


def test_a_job_stamps_no_last_run_outside_the_store(harness: PluginHarness, trainer: Trainer, foreign: Path) -> None:
    events = harness.run_job({"config_id": FOREIGN, "project_config": {**FORM, "id": FOREIGN}})

    assert events[-1]["event"] == "done"
    # Stamping it would read the other plugin's file and save what of it fits as a preset of timm's.
    assert harness.get("/configs").json() == []
    assert json.loads(foreign.read_text()) == FOREIGN_FILE
