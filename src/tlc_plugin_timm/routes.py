# Copyright 2026 3LC Inc.
# SPDX-License-Identifier: Apache-2.0
"""timm's own routes, as relative Litestar route handlers.

Returned by ``TimmPlugin.get_route_handlers()`` and served by the plugin's own app under ``/api/plugins/timm/``: the
model picker's list of timm's models and a model's details, and the preset bar's list, save and delete. Jobs, their
check and their list are the host's. Handlers are ``def`` (Litestar runs them in a threadpool) because timm and the
store block.
"""

from __future__ import annotations

from dataclasses import asdict, replace
from typing import TYPE_CHECKING, Any

from litestar import get, post
from litestar.exceptions import ValidationException
from litestar.params import FromPath

from tlc_plugin_timm.config_store import PRESET_ID, TimmConfig, config_store
from tlc_plugin_timm.model_registry import get_model_info, list_models
from tlc_plugin_timm.request import form_values

if TYPE_CHECKING:
    from litestar.handlers import BaseRouteHandler


def listed(preset: TimmConfig) -> dict[str, Any]:
    """A preset as the preset bar lists it: its id, name and times, and the form's values as the request's fields."""
    return {
        "id": preset.id,
        "name": preset.name,
        "created": preset.created,
        "last_run": preset.last_run,
        **form_values(asdict(preset)),
    }


def get_route_handlers() -> list[BaseRouteHandler]:
    """Build timm's route handlers (fresh per call, for per-app registration)."""

    @get("/models", sync_to_thread=True)
    def list_models_route() -> list[dict[str, Any]]:
        return list_models()

    @get("/models/{name:str}/info", sync_to_thread=True)
    def model_info(name: FromPath[str]) -> dict[str, Any]:
        return get_model_info(name)

    @get("/configs", sync_to_thread=True)
    def list_configs() -> list[dict[str, Any]]:
        """The saved presets, newest first."""
        return [listed(preset) for preset in config_store().list_configs()]

    @post("/configs", status_code=200, sync_to_thread=True)
    def save_config(data: dict[str, Any]) -> dict[str, Any]:
        """Save what the preset bar posts (the form's values, flat) under its name, as a new preset or over its id.

        A preset an earlier page saved keeps its earlier fields, so an earlier version still opens it as it was.
        """
        preset_id, name = str(data.get("id") or ""), str(data.get("name") or "")
        if preset_id and not PRESET_ID.fullmatch(preset_id):
            msg = "A preset's id is letters, digits, '_' and '-'"
            raise ValidationException(msg)
        store = config_store()
        stored = store.get_config(preset_id) if preset_id else None
        values = form_values(data)
        if stored is None:
            preset = TimmConfig(id=preset_id, name=name or "Untitled", request=values)
        else:
            preset = replace(stored, name=name or stored.name, request=values)
        preset = store.save_config(preset)
        return {"id": preset.id, "created": preset.created}

    @post("/configs/{config_id:str}/delete", status_code=200, sync_to_thread=True)
    def delete_config(config_id: FromPath[str]) -> dict[str, Any]:
        if PRESET_ID.fullmatch(config_id) and config_store().delete_config(config_id):
            return {"deleted": True}
        return {"error": "Not found"}

    return [list_models_route, model_info, list_configs, save_config, delete_config]
