# Copyright 2026 3LC Inc.
# SPDX-License-Identifier: Apache-2.0
"""The run body today's page and 0.2.6's send, its form inline under ``project_config``, is the same request as
the flat body: the model reads it through :func:`~tlc_plugin_timm.request.form_values`. It is self-contained, so a
remote GPU worker (which has no preset store of the host's) runs it as it is."""

from __future__ import annotations

from typing import Any

import pytest

pytest.importorskip("tlc_plugin_sdk.request")

from tlc_plugin_sdk.request import RequestProblems, validate_request

from tlc_plugin_timm.request import TimmRequest

FORM: dict[str, Any] = {
    "id": "c1",
    "name": "cfg",
    "project_name": "proj",
    "run_name": "",
    "model_name": "resnet50",
    "task_type": "classification",
    "image_column": "image",
    "label_column": "label",
    "train_table_url": "s3://b/t",
    "mode": "train",
    "params": {"epochs": "2"},
}


def _refused(body: dict[str, Any]) -> str:
    with pytest.raises(RequestProblems) as refused:
        validate_request(TimmRequest, body)
    return str(refused.value)


def test_an_inline_form_is_the_request() -> None:
    request = validate_request(TimmRequest, {"config_id": "c1", "project_name": "proj", "project_config": FORM})
    assert (request.config_id, request.project, request.model_name) == ("c1", "proj", "resnet50")
    assert (request.train_table_url, request.mode, request.epochs) == ("s3://b/t", "train", 2)
    # The preset's id comes from beside the form, and the form's own is the preset's.
    assert validate_request(TimmRequest, {"project_config": FORM}).config_id == ""


def test_a_key_neither_the_form_nor_the_host_has_is_refused() -> None:
    # Every key a released page sent is a field, a host's key or what the page detected; another one is a mistake.
    body = {"project_config": {**FORM, "future_field": 1}}
    assert _refused(body) == "future_field: Extra inputs are not permitted"


def test_a_body_without_a_form_names_what_the_request_lacks() -> None:
    lacks = "train_table_url: Field required\nmodel_name: Field required"
    assert _refused({"config_id": "", "project_config": {}}) == lacks
    for form in (None, "", ["not", "a", "form"]):
        assert _refused({"project_config": form}) == f"{lacks}\nproject_config: Extra inputs are not permitted"
