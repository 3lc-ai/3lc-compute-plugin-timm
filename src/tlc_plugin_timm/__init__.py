# Copyright 2026 3LC Inc.
# SPDX-License-Identifier: Apache-2.0
"""timm plugin: train a timm image classifier on 3LC tables, or collect 3LC metrics with one."""

from __future__ import annotations

import contextlib
from pathlib import Path
from typing import TYPE_CHECKING, Any

from tlc_plugin_sdk import ComputePlugin

from tlc_plugin_timm import routes as _routes
from tlc_plugin_timm.plan import plan_training
from tlc_plugin_timm.request import TimmRequest

if TYPE_CHECKING:
    from tlc_plugin_sdk.job_context import JobContext
    from tlc_plugin_sdk.request import Checked


def _stamp_last_run(config_id: str) -> None:
    """Record that the preset ``config_id`` was used for a finished run (best-effort, as the list shows it).

    A worker on another machine has its own store, where the preset is not: the stamp then lands nowhere, and the
    run is not failed for it.
    """
    if not config_id:
        return
    from tlc_plugin_timm.config_store import config_store

    with contextlib.suppress(Exception):
        config_store().update_last_run(config_id)


class TimmPlugin(ComputePlugin):
    """Train a timm image classifier on 3LC tables, or collect 3LC metrics with one, into a new 3LC run."""

    request_model = TimmRequest

    _ui_cache: str | None = None

    def initialise_runtime(self) -> None:
        """Load timm as the worker starts, so that the first check doesn't wait for it."""
        from tlc_plugin_sdk.request import RequestProblems

        from tlc_plugin_timm.plan import load_timm

        with contextlib.suppress(RequestProblems):
            load_timm()

    def get_ui_fragment(self) -> str:
        """The page, with the shared scripts of its checkpoint picker and its preset bar."""
        if self._ui_cache is None:
            from tlc_plugin_sdk.shared.data_source_ui import data_source_ui_script
            from tlc_plugin_sdk.shared.preset_ui import preset_ui_script
            from tlc_plugin_sdk.shared.ui_inject import inject_scripts

            raw = (Path(__file__).resolve().parent / "ui.html").read_text(encoding="utf-8")
            self._ui_cache = inject_scripts(raw, data_source_ui_script(), preset_ui_script())
        return self._ui_cache

    def check(self, request: TimmRequest) -> Checked:
        """What the job would run, or why it can't: the task, the columns, the rows, the model and the project."""
        return plan_training(request).checked()

    def run_job(self, ctx: JobContext) -> None:
        """Train or collect as the plan says, reporting the run as ``run`` and the job's result once it exists.

        The run goes into the request's project, else the train table's; a request may not name another project
        than the host's (``project_name``). A run that ended stamps the preset it came from (``config_id``).
        """
        request: TimmRequest = ctx.request
        plan = plan_training(request, host_project=str(ctx.params.get("project_name") or "").strip())
        plan.make(ctx)
        if not ctx.cancelled:
            _stamp_last_run(request.config_id)

    def get_route_handlers(self) -> list[Any]:
        """Serve the page's routes, and the SDK's ``/browse`` for the checkpoint picker."""
        from tlc_plugin_sdk.shared.data_source_routes import data_source_route_handlers

        return [*_routes.get_route_handlers(), *data_source_route_handlers()]
