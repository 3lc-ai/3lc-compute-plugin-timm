# Copyright 2026 3LC Inc.
# SPDX-License-Identifier: Apache-2.0
"""What a run reads is declared in the manifest, and the Hub — not the fragment — asks where it is."""

from __future__ import annotations

import tomllib
from pathlib import Path

import pytest

pytest.importorskip("tlc_plugin_sdk.request")

from tlc_plugin_timm.request import TimmRequest, form_values

PACKAGE = Path(__file__).resolve().parents[1] / "src" / "tlc_plugin_timm"


def test_the_manifests_run_body_keys_are_the_requests_fields_flat_and_as_the_page_nests_them() -> None:
    runtime = tomllib.loads((PACKAGE / "plugin.toml").read_text(encoding="utf-8"))["runtime"]
    flat = ["train_table_url", "val_table_url", "pretrained_model_url"]
    nested = [
        "project_config.train_table_url",
        "project_config.val_table_url",
        "project_config.params.pretrained_model_url",
    ]
    assert runtime["data_inputs"] == flat + nested
    assert all(TimmRequest.model_fields[key].annotation is str for key in flat)
    # Each nested key is the flat one's place in the page's body: the request reads it from there.
    for key, field in zip(nested, flat, strict=True):
        *path, last = key.split(".")
        body: dict[str, object] = {last: "s3://bucket/x"}
        for part in reversed(path):
            body = {part: body}
        assert form_values(body) == {field: "s3://bucket/x"}
    assert "data_outputs" not in runtime


def test_fragment_has_no_alias_override_card() -> None:
    from tlc_plugin_timm import TimmPlugin

    html = TimmPlugin().get_ui_fragment()
    for gone in ("_tlcFetchAndPopulateOverrides", "_tlcGetAliasOverrides", "alias-override-area"):
        assert gone not in html
    assert "_alias_overrides" not in (PACKAGE / "ui.html").read_text(encoding="utf-8")
