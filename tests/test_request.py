# Copyright 2026 3LC Inc.
# SPDX-License-Identifier: Apache-2.0
"""The request a timm job runs with: its defaults and rules, the bodies Compute dispatches from the page, the
presets' values, its title, and the tool made from it."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, get_args

import pytest
from conftest import PARAMS_0_2_6, PLUGIN_DIR, ROOT, TRAIN, TRAIN_ONLY, VAL, page_body
from tlc_plugin_sdk.mcp import request_tool, stale_tools
from tlc_plugin_sdk.request import RequestProblems, validate_request

from tlc_plugin_timm.request import EARLIER_PAGE, NO_MODEL, RENAMED, TimmRequest, form_values

CHECKPOINT = "/models/pets/best.pt"
ALIASES = {"enabled": True, "overrides": [{"token": "<DATA>", "path": "/data/pets"}]}
# The range of each number field on 0.2.6's page, by that page's names.
RELEASED_RANGES = {
    "epochs": (1, 1000),
    "batch_size": (1, 512),
    "num_workers": (0, 32),
    "image_size": (32, 1024),
    "lr": (0.00001, 1.0),
    "weight_decay": (0, 1.0),
    "warmup_epochs": (0, 50),
    "reprob": (0, 1),
    "mixup_alpha": (0, 1),
    "cutmix_alpha": (0, 1),
    "collection_epoch_start": (1, 1000),
    "collection_interval": (1, 100),
}
# The options of each select on that page.
RELEASED_OPTIONS = {
    "optimizer": ["adamw", "adam", "sgd", "lamb"],
    "scheduler": ["cosine", "step", "plateau"],
    "auto_augment": ["", "rand-m9-mstd0.5", "rand-m15-mstd0.5", "trivialaugment"],
    "image_embeddings_dim": ["0", "2", "3"],
    "image_embeddings_reducer": ["umap", "pacmap"],
}


def _request(**values: Any) -> TimmRequest:
    return TimmRequest(**{"train_table_url": TRAIN, "model_name": "resnet18", **values})


def _refusal(**values: Any) -> str:
    with pytest.raises(RequestProblems) as refused:
        validate_request(TimmRequest, {"train_table_url": TRAIN, "model_name": "resnet18", **values})
    return str(refused.value)


def _dispatched(body: dict[str, Any]) -> dict[str, Any]:
    """A page's body as Compute dispatches it to the worker: the project root and the run's alias overrides added."""
    return {**body, "project_root_url": ROOT, "_alias_overrides": ALIASES}


def test_a_train_table_and_a_model_are_all_a_request_needs() -> None:
    request = _request()
    assert (request.mode, request.epochs, request.batch, request.workers, request.imgsz) == ("train", 20, 32, 8, None)
    assert (request.lr0, request.auto_augment, request.collection_epoch_start) == (0.001, "rand-m9-mstd0.5", None)
    assert _refusal(train_table_url="") == "train_table_url: String should have at least 1 character"
    # The model is a start's: the check finds the tables without one, a start refuses none, and the tool asks for it.
    assert validate_request(TimmRequest, {"train_table_url": TRAIN}).model_name == ""
    for empty in ({}, {"model_name": " "}):
        with pytest.raises(RequestProblems) as refused:
            validate_request(TimmRequest, {"train_table_url": TRAIN, **empty}, to_start=True)
        assert str(refused.value) == f"model_name: {NO_MODEL}"
    assert request_tool(TimmRequest).inputSchema["required"] == ["train_table_url", "model_name"]


def test_the_defaults_are_those_0_2_6_s_page_started_with() -> None:
    # That page's defaults, with its numbers as text, are the request's, but for the image size: the page wrote
    # 224 in, and the request leaves it to the model.
    stored = {"train_table_url": TRAIN, "model_name": "resnet18", "params": PARAMS_0_2_6}
    page = validate_request(TimmRequest, form_values(stored))
    assert page.model_dump() == _request(imgsz=224).model_dump()


def test_each_number_s_range_and_each_choice_are_the_released_page_s() -> None:
    properties = TimmRequest.model_json_schema()["properties"]
    for name, (low, high) in RELEASED_RANGES.items():
        field = properties[RENAMED.get(name, name)]
        bounds = field if "minimum" in field else next(kind for kind in field["anyOf"] if "minimum" in kind)
        assert (bounds["minimum"], bounds["maximum"]) == (low, high), name
    for name, options in RELEASED_OPTIONS.items():
        choices = get_args(TimmRequest.model_fields[name].annotation)
        assert [str(choice) for choice in choices] == options, name


def test_values_out_of_range_are_refused_as_the_page_s_fields_never_did() -> None:
    assert _refusal(batch=513) == "batch: Input should be less than or equal to 512"
    assert _refusal(lr0=0) == "lr0: Input should be greater than or equal to 0.00001"
    assert _refusal(imgsz=16) == "imgsz: Input should be greater than or equal to 32"
    assert _refusal(optimizer="rmsprop") == "optimizer: Input should be 'adamw', 'adam', 'sgd' or 'lamb'"


def test_what_the_host_or_the_launch_context_adds_is_not_a_field() -> None:
    body = {
        "train_table_url": TRAIN,
        "model_name": "resnet18",
        "project_name": "Pets",
        "run_name": "first",
        "title": "x",
        "project_root_url": ROOT,
        "_alias_overrides": ALIASES,
    }
    assert validate_request(TimmRequest, body) == _request()
    assert _refusal(task_type="classification") == "task_type: Extra inputs are not permitted"


def test_collect_drops_the_fields_only_training_uses() -> None:
    train_only = {"epochs": 3, "lr0": 0.5, "collection_disable": True, "collection_epoch_start": 2}
    body = {"train_table_url": TRAIN, "model_name": "m", "mode": "collect"}
    request = validate_request(TimmRequest, {**body, **train_only})
    assert (request.epochs, request.lr0, request.collection_disable, request.collection_epoch_start) == (
        20,
        0.001,
        False,
        None,
    )
    # A value Collect drops isn't refused either.
    assert validate_request(TimmRequest, {**body, "epochs": 0})


def test_the_tool_says_which_fields_only_training_uses() -> None:
    properties = TimmRequest.model_json_schema()["properties"]
    for name, field in properties.items():
        assert field["description"].endswith("Only when mode is train.") == (name in TRAIN_ONLY), name


@pytest.mark.parametrize("mode", ["train", "collect"])
def test_the_body_compute_dispatches_from_the_page_is_the_request(mode: str) -> None:
    body = page_body(mode=mode, val_table_url=VAL, model_name="resnet18.a1_in1k", pretrained_model_url=CHECKPOINT)
    request = validate_request(TimmRequest, _dispatched({**body, "imgsz": 256, "run": "first"}))

    assert (request.mode, request.train_table_url, request.val_table_url) == (mode, TRAIN, VAL)
    assert (request.model_name, request.pretrained_model_url) == ("resnet18.a1_in1k", CHECKPOINT)
    assert (request.project, request.run, request.config_id) == ("", "first", "")
    assert (request.batch, request.workers, request.imgsz, request.image_embeddings_dim) == (32, 8, 256, 2)
    if mode == "train":
        assert (request.epochs, request.lr0, request.erasing, request.collection_epoch_interval) == (20, 0.001, 0, 1)
        # An empty Collection Start Epoch is left out: only the pass after training collects.
        assert request.collection_epoch_start is None
    else:
        assert request.model_dump(include=TRAIN_ONLY) == _request().model_dump(include=TRAIN_ONLY)


def test_the_nested_body_of_0_2_6_s_page_is_refused() -> None:
    form = {"model_name": "resnet18", "train_table_url": TRAIN, "params": {**PARAMS_0_2_6, "project_root_url": ROOT}}
    with pytest.raises(RequestProblems) as refused:
        validate_request(TimmRequest, _dispatched({"config_id": "", "project_name": "Pets", "project_config": form}))
    # Left open across the update, the page is said to be an earlier version's, in one sentence.
    assert refused.value.problems == [{"field": "", "message": EARLIER_PAGE}]


def test_the_page_s_earlier_names_are_the_request_s() -> None:
    renamed = {
        "num_workers": "4",
        "batch_size": "16",
        "image_size": "",
        "lr": "0.01",
        "collection_interval": "3",
        "reprob": "0.25",
        "write_full_embeddings": True,
    }
    values = form_values({"project_name": "Pets", "run_name": "first", "params": renamed})
    assert values == {
        "project": "Pets",
        "run": "first",
        "workers": "4",
        "batch": "16",
        "lr0": "0.01",
        "collection_epoch_interval": "3",
        "erasing": "0.25",
        "image_embeddings_keep_full": True,
    }
    assert set(RENAMED.values()) <= set(TimmRequest.model_fields)


def test_a_preset_saved_by_the_released_page_is_a_request_s_values() -> None:
    from dataclasses import asdict

    from tlc_plugin_timm.config_store import TimmConfig

    saved = TimmConfig(
        id="pets",
        name="Pets",
        run_name="first",
        project_name="Pets",
        model_name="resnet18",
        task_type="classification",
        train_table_url=TRAIN,
        image_column="image",
        label_column="label",
        params={**PARAMS_0_2_6, "image_size": "", "batch_size": "1024"},
        created="2026-06-01T10:00:00",
    )
    values = form_values(asdict(saved))
    assert values["batch"] == "1024"
    assert not {"id", "name", "created", "last_run", "task_type", "image_column", "label_column", "imgsz"} & set(values)
    # A value the released page let through is refused by the request, as a start refuses it.
    with pytest.raises(RequestProblems) as refused:
        validate_request(TimmRequest, values)
    assert str(refused.value) == "batch: Input should be less than or equal to 512"


def test_a_preset_this_page_saved_is_its_request_s_values_not_its_earlier_fields() -> None:
    from dataclasses import asdict

    from tlc_plugin_timm.config_store import TimmConfig

    form = {"model_name": "resnet50", "train_table_url": TRAIN, "batch": 16, "imgsz": 160, "mode": "collect"}
    saved = TimmConfig(id="pets", name="Pets", model_name="resnet18", params=PARAMS_0_2_6, request=form)
    # The request's values are the preset's; Collect leaves out what only training uses.
    assert form_values(asdict(saved)) == form
    assert form_values({"request": {**form, "mode": "train", "epochs": 3}})["epochs"] == 3
    assert "epochs" not in form_values({"request": {**form, "epochs": 3}})


def test_image_embeddings_take_the_page_s_text() -> None:
    assert _request(image_embeddings_dim="3").image_embeddings_dim == 3
    assert _refusal(image_embeddings_dim="4") == "image_embeddings_dim: Input should be 0, 2 or 3"


def test_a_preset_is_named_by_its_id_alone() -> None:
    assert _refusal(config_id="../presets/x") == "config_id: This is not the id of a saved preset: leave it empty"


def test_the_title_names_the_run_or_table_the_model_and_collect() -> None:
    assert _request().title() == "pets/train · resnet18"
    assert _request(run="first", mode="collect").title() == "first · resnet18 · Collect"


def test_the_title_starts_with_the_name_of_the_preset_the_form_came_from(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from tlc_plugin_sdk.shared import config_store as store

    from tlc_plugin_timm import config_store
    from tlc_plugin_timm.config_store import TimmConfig

    monkeypatch.setattr(store, "CONFIG_ROOT", tmp_path / "configs")
    monkeypatch.setattr(config_store, "_LEGACY_DIR", tmp_path / "legacy")
    saved = config_store.config_store().save_config(TimmConfig(name="Pets baseline"))
    assert _request(config_id=saved.id).title() == "Pets baseline · pets/train · resnet18"
    assert _request(config_id="gone").title() == "pets/train · resnet18"


def test_the_tool_file_is_the_request_model_s() -> None:
    assert stale_tools(PLUGIN_DIR) is None


def test_the_tool_describes_each_mode_and_names_its_output() -> None:
    description = re.sub(r"\s+", " ", TimmRequest.__doc__ or "")
    assert all(f"{mode} " in description for mode in get_args(TimmRequest.model_fields["mode"].annotation))
    assert "`run`" in description
    assert set(TimmRequest.outputs) == {"run"}


def test_the_tool_is_one_compute_makes_a_trainer_s_three_tools_of() -> None:
    # Compute adds an ``execution`` argument to a training plugin's tool, and the data plan and preparation tools
    # named after it, which a field of that name would clash with.
    tool = request_tool(TimmRequest)
    assert tool.name == "train_timm"
    assert "execution" not in tool.inputSchema["properties"]
    assert len(f"{tool.name}_prepare_data") <= 64
    assert tool.inputSchema["required"] == ["train_table_url", "model_name"]
