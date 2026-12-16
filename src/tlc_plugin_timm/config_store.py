# Copyright 2026 3LC Inc.
# SPDX-License-Identifier: Apache-2.0
"""timm's saved presets: what a preset holds, the store they are kept in, and the stamp of a preset's last run.

The JSON-on-disk CRUD lives in the shared :class:`tlc_plugin_sdk.shared.config_store.PluginConfigStore`.
"""

from __future__ import annotations

import contextlib
import json
import re
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from tlc_plugin_sdk.shared.config_store import PluginConfigStore

#: A saved preset's id: the name of its file in the store, so it names no file outside it. The store takes
#: any id as a file name, so the routes and the job check it first.
PRESET_ID = re.compile(r"[\w-]+")


@dataclass
class TimmConfig:
    """A saved preset: its name, and the form's values as the request's fields (``request``).

    A preset an earlier page saved has its form in the other fields, by their earlier names, and no ``request``. A
    save leaves them as they were read, so an earlier version still opens such a preset with its values; one it
    opens that this page saved is empty.
    """

    id: str = ""
    name: str = ""
    run_name: str = ""  # 3LC Run name (empty = random)
    project_name: str = ""  # 3LC project for Run association
    model_name: str = ""  # timm model name, e.g. "resnet50", "vit_base_patch16_224"
    task_type: str = ""  # "classification" or "feature_extraction"
    train_table_url: str = ""
    val_table_url: str = ""
    use_latest: bool = False  # Resolve .latest() at train time
    mode: str = "train"  # "train" or "collect"
    image_column: str = ""  # Auto-detected or user-specified
    label_column: str = ""  # Auto-detected or user-specified
    params: dict[str, Any] = field(default_factory=dict)
    created: str = ""
    last_run: str | None = None
    request: dict[str, Any] = field(default_factory=dict)


# Pre-standardization location, migrated into ~/.3lc-plugin-configs/timm/ on
# first store construction. Remove once the cutover is complete.
_LEGACY_DIR = Path.home() / ".3lc-training" / "timm-configs"


def config_store() -> PluginConfigStore[TimmConfig]:
    """Return a store for timm saved configs (cheap; not cached)."""
    return PluginConfigStore(TimmConfig, "timm", legacy_dir=_LEGACY_DIR)


def stamp_last_run(config_id: str) -> None:
    """Record that the preset ``config_id`` was used for a finished run, as the preset bar lists it (best-effort).

    Only ``last_run`` changes: the rest of the file stays as the version that saved it wrote it. A worker on another
    machine has its own store, where the preset is not: the stamp then lands nowhere, and the run is not failed for
    it.
    """
    if not PRESET_ID.fullmatch(config_id):
        return
    with contextlib.suppress(Exception):
        path = config_store().directory / f"{config_id}.json"
        stored = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(stored, dict):
            stored["last_run"] = datetime.now(UTC).isoformat()
            path.write_text(json.dumps(stored, indent=2), encoding="utf-8")
