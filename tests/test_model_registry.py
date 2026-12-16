# Copyright 2026 3LC Inc.
# SPDX-License-Identifier: Apache-2.0
"""The model list GET /models answers, on a fake of timm's listing."""

from __future__ import annotations

import sys
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest

from tlc_plugin_timm import model_registry


class FakeTimm(ModuleType):
    """timm's listing, failing until told otherwise."""

    def __init__(self) -> None:
        super().__init__("timm")
        self.failing = True
        self.calls = 0

    def list_models(self, *, pretrained: bool) -> list[str]:
        self.calls += 1
        if self.failing:
            msg = "the hub cache could not be read"
            raise RuntimeError(msg)
        assert pretrained
        return ["resnet50.a1_in1k", "convnext_atto.d2_in1k"]

    def get_pretrained_cfg(self, name: str) -> Any:
        tag = name.split(".")[1]
        return SimpleNamespace(input_size=(3, 224, 224), num_classes=1000, tag=tag)


@pytest.fixture
def timm(monkeypatch: pytest.MonkeyPatch) -> FakeTimm:
    fake = FakeTimm()
    monkeypatch.setitem(sys.modules, "timm", fake)
    monkeypatch.setattr(model_registry, "_models_cache", None)
    return fake


def test_a_failed_listing_is_asked_again(timm: FakeTimm) -> None:
    assert model_registry.list_models() == []

    # Once timm can list, the picker gets the models without a restart; the list is then kept.
    timm.failing = False
    models = model_registry.list_models()
    assert models == [
        {
            "name": "convnext_atto.d2_in1k",
            "family": "convnext",
            "popular": False,
            "image_size": 224,
            "num_classes": 1000,
            "dataset": "ImageNet-1k",
        },
        {
            "name": "resnet50.a1_in1k",
            "family": "resnet",
            "popular": True,
            "image_size": 224,
            "num_classes": 1000,
            "dataset": "ImageNet-1k",
        },
    ]
    assert model_registry.list_models() is models
    assert timm.calls == 2


def test_a_model_timm_cant_build_is_said_without_timm_s_words(timm: FakeTimm) -> None:
    def create_model(name: str, *, pretrained: bool) -> Any:
        msg = f"Unknown model ({name}) at /private/cache"
        raise RuntimeError(msg)

    timm.create_model = create_model  # type: ignore[attr-defined]
    assert model_registry.get_model_info("no_such_model") == {
        "name": "no_such_model",
        "error": "timm can't build a model of this name",
    }
