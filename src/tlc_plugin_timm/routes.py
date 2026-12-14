# Copyright 2026 3LC Inc.
# SPDX-License-Identifier: Apache-2.0
"""Custom routes for the timm plugin, as relative Litestar route handlers.

Returned by ``TimmPlugin.get_route_handlers()`` and served by the plugin's own app
(in-process for host mode, reverse-proxied for venv) under ``/api/plugins/timm/`` —
no static node on the main app, so nothing shadows the generic ``/run`` route. Job
submission / cancellation / queue state stay host-managed via
``/api/plugins/<id>/run`` + ``/api/plugins/jobs`` and the unified ``run_job``
contract. Handlers are ``def`` (Litestar runs them in a threadpool) because they
touch the config store and the ``tlc`` SDK, which block.
"""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING, Any

from litestar import get, post
from litestar.exceptions import ValidationException
from litestar.params import FromPath

from tlc_plugin_timm.config_store import PRESET_ID, TimmConfig, config_store
from tlc_plugin_timm.model_registry import get_model_info, list_models
from tlc_plugin_timm.task_detection import detect_task

if TYPE_CHECKING:
    from litestar.handlers import BaseRouteHandler


def _config_from_body(data: dict[str, Any]) -> TimmConfig:
    """A preset from a save's body: the preset's fields it has, the defaults for the others, "Untitled" unnamed."""
    known = {field.name for field in dataclasses.fields(TimmConfig)}
    return TimmConfig(**{"name": "Untitled", **{key: value for key, value in data.items() if key in known}})


def get_route_handlers() -> list[BaseRouteHandler]:
    """Build timm's custom route handlers (fresh per call, for per-app registration)."""

    @get("/models", sync_to_thread=True)
    def list_models_route() -> list[dict[str, Any]]:
        return list_models()

    @get("/models/{name:str}/info", sync_to_thread=True)
    def model_info(name: FromPath[str]) -> dict[str, Any]:
        return get_model_info(name)

    @post("/detect-task", status_code=200, sync_to_thread=True)
    def detect_task_route(data: dict[str, Any]) -> dict[str, Any]:
        url = str(data.get("url", "")).strip()
        if not url:
            return {"error": "url is required"}
        return detect_task(url)

    @get("/configs", sync_to_thread=True)
    def list_configs() -> list[dict[str, Any]]:
        return [dataclasses.asdict(c) for c in config_store().list_configs()]

    @post("/configs", status_code=200, sync_to_thread=True)
    def save_config(data: dict[str, Any]) -> dict[str, Any]:
        config = _config_from_body(data)
        if config.id and not PRESET_ID.fullmatch(str(config.id)):
            msg = "A preset's id is letters, digits, '_' and '-'"
            raise ValidationException(msg)
        config = config_store().save_config(config)
        return {"id": config.id, "created": config.created}

    @post("/configs/{config_id:str}/delete", status_code=200, sync_to_thread=True)
    def delete_config(config_id: FromPath[str]) -> dict[str, Any]:
        if config_store().delete_config(config_id):
            return {"deleted": True}
        return {"error": "Not found"}

    return [
        list_models_route,
        model_info,
        detect_task_route,
        list_configs,
        save_config,
        delete_config,
    ]
