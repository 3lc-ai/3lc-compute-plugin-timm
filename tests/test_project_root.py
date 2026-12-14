# Copyright 2026 3LC Inc.
# SPDX-License-Identifier: Apache-2.0
"""``run_job`` hands the trainer the project root the job carries (``ctx.project_root_url``).

That train and collect make their run under it is ``test_timm_trainer.py``'s, with real torch and timm.
"""

from __future__ import annotations

import sys
import threading
import types
from pathlib import Path
from typing import Any

import pytest
from tlc_plugin_sdk import JobContext

from tlc_plugin_timm import TimmPlugin

_INLINE_CONFIG = {
    "id": "c1",
    "project_name": "proj",
    "model_name": "resnet18",
    "train_table_url": "s3://b/t",
    "mode": "train",
    "params": {},
}


def _run_job_params(monkeypatch: pytest.MonkeyPatch, ctx: Any) -> dict[str, Any]:
    captured: dict[str, Any] = {}

    def fake_train(tables: dict[str, Any], params: dict[str, Any], callbacks: dict[str, Any]) -> dict[str, Any]:
        captured.update(params)
        return {}

    # The trainer imports torch at module level; CI installs the plugin without it. run_job imports the
    # trainer lazily, so a stand-in module is enough to see the params it hands over.
    stub = types.ModuleType("tlc_plugin_timm.trainer")
    vars(stub)["train"] = fake_train
    vars(stub)["collect"] = fake_train
    monkeypatch.setitem(sys.modules, "tlc_plugin_timm.trainer", stub)
    TimmPlugin().run_job(ctx)
    return captured


def test_run_job_hands_the_stamped_root_to_the_trainer(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    ctx = JobContext(
        "j1",
        {"project_config": _INLINE_CONFIG, "project_root_url": "s3://bucket/root/"},
        tmp_path,
        sink=lambda _event: None,
        cancel_event=threading.Event(),
    )
    params = _run_job_params(monkeypatch, ctx)
    assert params["_project_root_url"] == "s3://bucket/root"


class _NoRootContext:
    """A context whose worker cannot name a root (no stamped key, no ``tlc`` root)."""

    job_id = "j2"
    cancelled = False
    project_root_url = ""

    def __init__(self) -> None:
        self.params = {"project_config": _INLINE_CONFIG}

    def __getattr__(self, name: str) -> Any:
        return lambda *args, **kwargs: None


def test_run_job_without_a_root_leaves_it_empty(monkeypatch: pytest.MonkeyPatch) -> None:
    params = _run_job_params(monkeypatch, _NoRootContext())
    assert params["_project_root_url"] == ""
