# Copyright 2026 3LC Inc.
# SPDX-License-Identifier: Apache-2.0
"""The presets the preset bar lists, saves and stamps: one this page saved, and one 0.2.6's page saved, which keeps
the fields that version reads."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("tlc_plugin_sdk.request")

from conftest import PARAMS_0_2_6, PLUGIN_DIR, TRAIN, VAL, Trainer
from tlc_plugin_sdk.harness import PluginHarness
from tlc_plugin_sdk.shared.config_store import PluginConfigStore

from tlc_plugin_timm.config_store import stamp_last_run

OLD_ID = "6f1d8c1e-0d0f-4d55-9a4e-3f2b8b0a7c11"
# A preset file as 0.2.6 wrote it.
OLD_FILE: dict[str, Any] = {
    "id": OLD_ID,
    "name": "Pets baseline",
    "run_name": "first",
    "project_name": "Pets",
    "model_name": "resnet50.a1_in1k",
    "task_type": "classification",
    "train_table_url": TRAIN,
    "val_table_url": VAL,
    "use_latest": False,
    "mode": "train",
    "image_column": "image",
    "label_column": "label",
    "params": {**PARAMS_0_2_6, "epochs": "5", "image_size": "160"},
    "created": "2026-09-01T10:00:00+00:00",
    "last_run": None,
}
# What the preset bar posts for a preset: its id (empty for a new one), name and times, and the form's values.
POSTED: dict[str, Any] = {
    "id": "",
    "name": "Quick",
    "created": "",
    "last_run": None,
    "train_table_url": TRAIN,
    "model_name": "resnet18",
    "mode": "train",
    "epochs": 3,
    "imgsz": 64,
    "auto_augment": "",
}


@dataclass
class TimmConfig026:
    """A preset as 0.2.6 reads one."""

    id: str = ""
    name: str = ""
    run_name: str = ""
    project_name: str = ""
    model_name: str = ""
    task_type: str = ""
    train_table_url: str = ""
    val_table_url: str = ""
    use_latest: bool = False
    mode: str = "train"
    image_column: str = ""
    label_column: str = ""
    params: dict[str, Any] = field(default_factory=dict)
    created: str = ""
    last_run: str | None = None


@pytest.fixture
def harness(trainer: Trainer, presets: Path) -> Any:
    with PluginHarness.from_manifest(PLUGIN_DIR, config_root=presets) as harnessed:
        yield harnessed


@pytest.fixture
def old_file(presets: Path) -> Path:
    path = presets / "timm" / f"{OLD_ID}.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(OLD_FILE, indent=2))
    return path


def test_a_preset_0_2_6_saved_lists_with_its_values_as_the_request_s(harness: PluginHarness, old_file: Path) -> None:
    (listed,) = harness.get("/configs").json()
    assert {key: listed.pop(key) for key in ("id", "name", "created", "last_run")} == {
        "id": OLD_ID,
        "name": "Pets baseline",
        "created": OLD_FILE["created"],
        "last_run": None,
    }
    assert (listed["project"], listed["run"], listed["model_name"]) == ("Pets", "first", "resnet50.a1_in1k")
    assert (listed["epochs"], listed["imgsz"], listed["batch"], listed["erasing"]) == ("5", "160", "32", "0.0")
    assert (listed["train_table_url"], listed["val_table_url"], listed["image_embeddings_keep_full"]) == (
        TRAIN,
        VAL,
        False,
    )
    assert not {"task_type", "image_column", "label_column", "params", "request", "project_name"} & set(listed)


def test_a_new_preset_lists_as_it_was_posted(harness: PluginHarness) -> None:
    saved = harness.post("/configs", json_body=POSTED).json()
    assert saved["id"] and saved["created"]
    (listed,) = harness.get("/configs").json()
    assert listed == {
        **POSTED,
        "id": saved["id"],
        "created": saved["created"],
    }


def test_a_save_over_a_preset_0_2_6_saved_keeps_what_0_2_6_reads(harness: PluginHarness, old_file: Path) -> None:
    harness.post("/configs", json_body={**POSTED, "id": OLD_ID, "name": "Pets, quicker"})
    stored = json.loads(old_file.read_text())
    form = {key: value for key, value in POSTED.items() if key not in ("id", "name", "created", "last_run")}
    assert stored == {**OLD_FILE, "name": "Pets, quicker", "request": form}
    (listed,) = harness.get("/configs").json()
    assert (listed["name"], listed["model_name"], listed["epochs"], listed["created"]) == (
        "Pets, quicker",
        "resnet18",
        3,
        OLD_FILE["created"],
    )
    assert "project" not in listed, "the form saved over it, not the one it had"

    # 0.2.6 opens it with the form it saved; one this page made, it opens empty.
    old_store = PluginConfigStore(TimmConfig026, "timm")
    reopened = old_store.get_config(OLD_ID)
    assert reopened is not None
    assert (reopened.model_name, reopened.params["epochs"]) == ("resnet50.a1_in1k", "5")
    new_id = harness.post("/configs", json_body=POSTED).json()["id"]
    opened = old_store.get_config(new_id)
    assert opened is not None
    assert opened == TimmConfig026(id=new_id, name="Quick", created=opened.created)


def test_the_stamp_of_a_run_changes_only_the_preset_s_last_run(harness: PluginHarness, old_file: Path) -> None:
    stamp_last_run(OLD_ID)
    stored = json.loads(old_file.read_text())
    assert stored.pop("last_run")
    assert stored == {key: value for key, value in OLD_FILE.items() if key != "last_run"}
    # An id that names no preset, or names a file outside the store, stamps nothing.
    stamp_last_run("gone")
    stamp_last_run("../timm/" + OLD_ID)
    assert [path.name for path in old_file.parent.iterdir()] == [old_file.name]
