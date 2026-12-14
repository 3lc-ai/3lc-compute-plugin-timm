# Copyright 2026 3LC Inc.
# SPDX-License-Identifier: Apache-2.0
"""The page in a browser, on the packaged runtime: what it shows for a table with labels, one without, and one it
cannot use; its model picker; the presets it lists and saves; the body Start posts to /run in each mode, and what it
says when Compute refuses the start."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("tlc_plugin_sdk.request")
pytest.importorskip("tlc_plugin_sdk.page_harness")

from conftest import PAGE_PARAMS, PLUGIN_DIR, ROOT, TRAIN, VAL, Trainer
from tlc_plugin_sdk.harness import PluginHarness
from tlc_plugin_sdk.page_harness import PluginPage, open_page

from tlc_plugin_timm import routes

UNLABELLED = f"{ROOT}/Pets/datasets/pets/tables/unlabelled"
NO_IMAGES = f"{ROOT}/Pets/datasets/pets/tables/scores"
BROKEN = f"{ROOT}/Pets/datasets/pets/tables/broken"
CHECKPOINT = "/models/pets/best.pt"
START, COLLECT = "Start timm Training", "Start Collection"
# What /models lists: the popular models first on the page, the others under their family.
MODELS = [
    {"name": "convnext_atto.d2_in1k", "family": "convnext", "popular": False, "image_size": 288},
    {"name": "resnet18.a1_in1k", "family": "resnet", "popular": False, "image_size": 224, "dataset": "ImageNet-1k"},
    {"name": "resnet50.a1_in1k", "family": "resnet", "popular": True, "image_size": 224, "dataset": "ImageNet-1k"},
    {
        "name": "vit_small_patch16_224.augreg_in21k",
        "family": "vit",
        "popular": True,
        "image_size": 224,
        "dataset": "ImageNet-21k",
    },
]
PROJECT = {"project_name": "Pets", "project_url": f"{ROOT}/Pets", "project_root_url": ROOT}
NO_TASK = {"task": "unknown", "image_column": "", "label_column": "", "num_classes": 0, "class_names": []}
# What /detect-task answers for each table.
DETECTED: dict[str, dict[str, Any]] = {
    TRAIN: {
        "task": "classification",
        "image_column": "image",
        "label_column": "label",
        "num_classes": 3,
        "class_names": ["cat", "dog", "bird"],
        **PROJECT,
        "details": "Detected: classification (3 classes)",
    },
    VAL: {
        "task": "classification",
        "image_column": "image",
        "label_column": "label",
        "num_classes": 3,
        "class_names": ["cat", "dog", "bird"],
        **PROJECT,
        "details": "Detected: classification (3 classes)",
    },
    UNLABELLED: {
        "task": "feature_extraction",
        "image_column": "image",
        "label_column": "",
        "num_classes": 0,
        "class_names": [],
        **PROJECT,
        "details": "Detected: feature_extraction",
    },
    NO_IMAGES: {**NO_TASK, **PROJECT, "details": "Detected: unknown"},
    BROKEN: {
        **NO_TASK,
        "project_name": "",
        "details": "Could not load table: No table at broken",
        "error": "Could not load table: No table at broken",
    },
}
SHOWN = """() => {
  const text = id => document.getElementById(id).textContent;
  const button = id => { const b = document.getElementById(id); return [b.disabled, b.title, b.textContent]; };
  return {
    task: [text('tm-task-badge'), text('tm-task-detail')],
    classes: text('tm-class-names'),
    columns: [text('tm-image-col'), text('tm-label-col'), text('tm-num-classes')],
    project: document.getElementById('tm-3lc-project').value,
    mode: [document.getElementById('tm-mode-train').getAttribute('aria-pressed'),
      document.getElementById('tm-mode-collect').getAttribute('aria-pressed'), text('tm-mode-help').trim()],
    train: button('tm-mode-train'),
    training_fields: document.getElementById('tm-train-params').style.display,
    start: [...button('tm-train-btn'), text('tm-train-why')],
    swap: button('tm-swap-btn').slice(0, 2),
  };
}"""
DROPDOWN = """() => [...document.querySelectorAll('#tm-model-dropdown > div')].map(row =>
  row.className.includes('family') ? row.textContent
    : [row.querySelector('.tm-model-name').textContent,
      (row.querySelector('.tm-model-meta') || {}).textContent || ''])"""
# Each model's info, from /models/{name}/info.
INFO = {"input_size": [3, 256, 256], "image_size": 256, "num_features": 512, "num_params_m": 11.7}
UNKNOWN_MODEL = "no_such_model"


def _model_info(name: str) -> dict[str, Any]:
    """``/models/{name}/info``: timm's error for a name it doesn't know."""
    if name not in {model["name"] for model in MODELS} | {"resnet50"}:
        return {"name": name, "error": f"Unknown model ({name})"}
    return {"name": name, **INFO}


@pytest.fixture
def page(trainer: Trainer, presets: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    # The routes read timm and the table: their answers are faked.
    monkeypatch.setattr(routes, "list_models", lambda: MODELS)
    monkeypatch.setattr(routes, "get_model_info", _model_info)
    monkeypatch.setattr(routes, "detect_task", lambda url: DETECTED[url])
    with PluginHarness.from_manifest(PLUGIN_DIR, config_root=presets) as harness, open_page(harness) as opened:
        opened.frame.wait_for_function("() => !document.getElementById('tm-presets-select').disabled")
        yield opened
        assert opened.errors == []


def _shown(page: PluginPage) -> dict[str, Any]:
    shown: dict[str, Any] = page.frame.evaluate(SHOWN)
    return shown


def _choose(page: PluginPage, url: str, badge: str) -> None:
    """Choose the train table, and wait until the page has read it."""
    page.set("#tm-train-url", url)
    page.frame.wait_for_function(
        "badge => document.getElementById('tm-task-badge').textContent === badge", arg=badge, timeout=5000
    )


def _pick_model(page: PluginPage, name: str) -> None:
    """Pick a model in the picker, and wait until its info is in."""
    page.frame.click("#tm-model-search")
    page.frame.click(f".tm-model-item:has-text('{name}')")
    page.frame.wait_for_function("() => document.getElementById('tm-model-info').textContent !== ''")


def _type_model(page: PluginPage, name: str) -> None:
    """Type a model's name in the picker, and wait until its info is in."""
    page.set("#tm-model-search", name)
    page.frame.wait_for_function("() => document.getElementById('tm-model-info').textContent !== ''", timeout=5000)


def _start(page: PluginPage) -> dict[str, Any]:
    """Press Start; return the body of the job it started."""
    page.frame.click("#tm-train-btn")
    page.frame.wait_for_function("() => document.getElementById('tm-log').textContent.includes('job submitted')")
    (started,) = page.started()
    return dict(started)


def test_before_a_train_table_start_says_what_it_needs(page: PluginPage) -> None:
    shown = _shown(page)
    assert shown["task"] == ["--", ""]
    assert shown["mode"] == ["true", "false", "Train a model with 3LC metrics collection."]
    assert shown["start"] == [
        True,
        f"Choose a train table to enable {START}.",
        START,
        f"Choose a train table to enable {START}.",
    ]
    assert shown["swap"] == [True, "Nothing to swap: both table fields are empty."]
    assert ("GET", "/models", None) in page.requests
    assert page.started() == []


def test_a_table_with_labels_shows_its_task_classes_columns_and_project(page: PluginPage) -> None:
    _choose(page, TRAIN, "classification")
    shown = _shown(page)
    assert shown["task"] == ["classification", "3 classes"]
    assert shown["classes"] == "cat, dog, bird"
    assert shown["columns"] == ["image", "label", " (3 classes)"]
    # An empty 3LC Project takes the table's.
    assert shown["project"] == "Pets"
    assert shown["train"] == [False, "", "Train"]
    assert shown["start"][1:] == [f"Choose a model to enable {START}.", START, f"Choose a model to enable {START}."]
    assert shown["swap"] == [False, "Swap train / val URLs"]
    assert [body for _, path, body in page.requests if path == "/detect-task"] == [{"url": TRAIN}]


def test_a_table_without_labels_switches_the_page_to_collect(page: PluginPage) -> None:
    _choose(page, UNLABELLED, "feature extraction")
    shown = _shown(page)
    assert shown["columns"] == ["image", "--", ""]
    assert shown["mode"] == ["false", "true", "Run inference and collect embeddings + predictions (no training)."]
    assert shown["train"] == [True, "Choose a train table with a label column to enable Train.", "Train"]
    assert shown["training_fields"] == "none"
    assert shown["start"][1:] == [
        f"Choose a model to enable {COLLECT}.",
        COLLECT,
        f"Choose a model to enable {COLLECT}.",
    ]


def test_a_table_it_cannot_read_or_without_images_keeps_start_disabled(page: PluginPage) -> None:
    page.set("#tm-model-search", "resnet18")
    _choose(page, BROKEN, "error")
    shown = _shown(page)
    assert shown["task"] == ["error", "Could not load table: No table at broken"]
    why = f"Choose another train table to enable {START}: this one could not be read."
    assert shown["start"] == [True, why, START, why]

    _choose(page, NO_IMAGES, "unknown")
    why = f"Choose a train table with an image column to enable {START}."
    assert _shown(page)["start"] == [True, why, START, why]


def test_the_model_picker_lists_popular_models_first_and_takes_the_picked_models_image_size(
    page: PluginPage,
) -> None:
    page.frame.click("#tm-model-search")
    assert page.frame.evaluate(DROPDOWN) == [
        "POPULAR",
        ["resnet50.a1_in1k", "224px · ImageNet-1k"],
        ["vit_small_patch16_224.augreg_in21k", "224px · ImageNet-21k"],
        "CONVNEXT",
        ["convnext_atto.d2_in1k", "288px"],
        "RESNET",
        ["resnet18.a1_in1k", "224px · ImageNet-1k"],
    ]
    page.set("#tm-model-search", "vit")
    assert page.frame.evaluate(DROPDOWN) == ["VIT", ["vit_small_patch16_224.augreg_in21k", "224px · ImageNet-21k"]]

    page.set("#tm-model-search", "")
    _pick_model(page, "resnet18.a1_in1k")
    assert page.frame.evaluate("() => document.getElementById('tm-model-search').value") == "resnet18.a1_in1k"
    assert page.frame.evaluate("() => document.getElementById('tm-model-info').textContent") == (
        "11.7M params · 256px · 512d embeddings"
    )
    # The model's input size replaces the Image Size typed or saved before.
    assert page.frame.evaluate("() => document.getElementById('tm-imgsz').value") == "256"
    assert ("GET", "/models/resnet18.a1_in1k/info", None) in page.requests


@pytest.mark.parametrize("mode", ["train", "collect"])
def test_start_posts_the_form_inline_with_the_project(page: PluginPage, mode: str) -> None:
    _choose(page, TRAIN, "classification")
    page.set("#tm-val-url", VAL)
    _pick_model(page, "resnet18.a1_in1k")
    page.set("#tm-run-name", "first")
    page.set("#tm-pretrained-url", CHECKPOINT)
    if mode == "collect":
        page.frame.click("#tm-mode-collect")
    assert _shown(page)["start"] == [False, "", COLLECT if mode == "collect" else START, ""]

    started = _start(page)
    # Collect hides the training fields, and still sends them.
    form = {
        "run_name": "first",
        "project_name": "Pets",
        "model_name": "resnet18.a1_in1k",
        "mode": mode,
        "task_type": "classification",
        "train_table_url": TRAIN,
        "val_table_url": VAL,
        "use_latest": False,
        "image_column": "image",
        "label_column": "label",
        "params": {**PAGE_PARAMS, "image_size": "256", "pretrained_model_url": CHECKPOINT},
    }
    assert started == {"config_id": "", "project_name": "Pets", "project_config": {**form, "id": "", "name": ""}}
    # A start clears Run Name, and Start is ready for the next.
    assert page.frame.evaluate("() => document.getElementById('tm-run-name').value") == ""
    assert _shown(page)["start"][0] is False


def test_a_project_typed_after_the_table_goes_to_the_top_of_the_body(page: PluginPage) -> None:
    # Typed before the table, the table's project replaces it once the table is read.
    page.set("#tm-3lc-project", "Breeds")
    _choose(page, TRAIN, "classification")
    assert _shown(page)["project"] == "Pets"
    page.set("#tm-3lc-project", "Breeds")
    _type_model(page, "resnet50")

    started = _start(page)
    assert started["project_name"] == "Breeds"
    assert started["project_config"]["project_name"] == "Breeds"
    # A name typed in the picker is sent as typed, with its input size as the Image Size.
    assert started["project_config"]["model_name"] == "resnet50"
    assert started["project_config"]["params"]["image_size"] == "256"


# The Hub's answer to a start Compute refuses: Compute's 400 carries the job's check's sentences, one
# "field: message" per line, as its detail, and the Hub rejects the page's request with the detail as the message.
REFUSE_RUNS = """detail => {
  const answer = hubPort.onmessage;
  window.refused = [];
  hubPort.onmessage = message => {
    const data = message.data;
    const run = data.method === 'compute.request' && String(data.args[0]).split('?')[0].endsWith('/run');
    if (data.type === 'call' && run) {
      refused.push(JSON.parse(data.args[1].body));
      const error = {code: 'http', message: detail, status: 400, statusText: 'Bad Request'};
      hubPort.postMessage({v: 1, type: 'reply', id: data.id, ok: false, error});
      return;
    }
    return answer(message);
  };
}"""


def test_a_start_compute_refuses_shows_its_sentences_and_can_be_pressed_again(page: PluginPage) -> None:
    refusal = "batch: The training table has 48 rows to train on, fewer than one batch: lower Batch to 48 or less"
    page.hub.evaluate(REFUSE_RUNS, refusal)
    _choose(page, TRAIN, "classification")
    _pick_model(page, "resnet18.a1_in1k")
    page.set("#tm-batch", "64")
    page.set("#tm-run-name", "first")

    page.frame.click("#tm-train-btn")
    page.frame.wait_for_function("() => document.getElementById('tm-log').textContent.includes('Not started')")
    assert page.frame.evaluate("() => document.getElementById('tm-log').textContent").endswith(
        f"Not started: {refusal}"
    )
    (refused,) = page.hub.evaluate("refused")
    assert refused["project_config"]["params"]["batch_size"] == "64"
    # Nothing started: Run Name is kept, and Start is ready for the corrected form.
    assert page.started() == []
    assert page.frame.evaluate("() => document.getElementById('tm-run-name').value") == "first"
    assert _shown(page)["start"] == [False, "", START, ""]


def test_a_typed_model_name_gets_its_info_as_a_picked_one_does(page: PluginPage) -> None:
    _pick_model(page, "resnet18.a1_in1k")
    page.set("#tm-imgsz", "224")

    # Typed by hand, as the field is left: its info replaces the picked model's, its input size the Image Size.
    page.set("#tm-model-search", "resnet50")
    page.frame.wait_for_function("() => document.getElementById('tm-imgsz').value === '256'", timeout=5000)
    assert ("GET", "/models/resnet50/info", None) in page.requests
    info = "() => document.getElementById('tm-model-info').textContent"
    assert page.frame.evaluate(info) == "11.7M params · 256px · 512d embeddings"

    # A name timm doesn't know says so, rather than keeping the last model's info.
    page.set("#tm-model-search", UNKNOWN_MODEL)
    page.frame.wait_for_function(f"() => ({info})().startsWith('Error')", timeout=5000)
    assert page.frame.evaluate(info) == f"Error: Unknown model ({UNKNOWN_MODEL})"

    # An emptied field shows no model's info.
    page.set("#tm-model-search", "")
    assert page.frame.evaluate(info) == ""

    # A filter typed, then a model clicked: leaving the field asks for the filter's info too, and the click's
    # model is the one shown.
    page.frame.fill("#tm-model-search", "vit")
    page.frame.click(".tm-model-item:has-text('vit_small')")
    page.frame.wait_for_function(f"() => ({info})() !== ''", timeout=5000)
    assert page.frame.evaluate("() => document.getElementById('tm-model-search').value") == (
        "vit_small_patch16_224.augreg_in21k"
    )
    assert page.frame.evaluate(info) == "11.7M params · 256px · 512d embeddings"


OLD_ID = "6f1d8c1e-0d0f-4d55-9a4e-3f2b8b0a7c11"
OLD_CONFIG: dict[str, Any] = {
    "id": OLD_ID,
    "name": "2026-09-01 resnet50 classification",
    "run_name": "",
    "project_name": "Pets",
    "model_name": "resnet50.a1_in1k",
    "mode": "train",
    "task_type": "classification",
    "train_table_url": TRAIN,
    "val_table_url": "",
    "use_latest": False,
    "image_column": "image",
    "label_column": "label",
    "params": {**PAGE_PARAMS, "epochs": "5", "image_size": "288"},
    "created": "2026-09-01T10:00:00+00:00",
    "last_run": None,
}


def test_presets_list_the_saved_configs_and_a_picked_one_starts_with_its_id(
    trainer: Trainer, presets: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(routes, "list_models", lambda: MODELS)
    monkeypatch.setattr(routes, "get_model_info", _model_info)
    monkeypatch.setattr(routes, "detect_task", lambda url: DETECTED[url])
    with PluginHarness.from_manifest(PLUGIN_DIR, config_root=presets) as harness:
        # A config 0.2.6's page saved.
        assert harness.post("/configs", json_body=OLD_CONFIG).status_code == 200
        with open_page(harness) as page:
            page.frame.wait_for_function("() => !document.getElementById('tm-presets-select').disabled")
            options = page.frame.evaluate(
                "() => [...document.getElementById('tm-presets-select').options].map(o => [o.value, o.textContent])"
            )
            assert options[0] == ["", "Default settings"]
            assert options[1][0] == OLD_ID
            # The name, the model and task, and when it was saved.
            assert options[1][1].startswith(
                "2026-09-01 resnet50 classification — resnet50.a1_in1k · classification · saved"
            )

            page.frame.select_option("#tm-presets-select", OLD_ID)
            page.frame.wait_for_function(
                "() => document.getElementById('tm-task-badge').textContent === 'classification'"
                " && document.getElementById('tm-model-info').textContent !== ''"
            )
            fields = page.frame.evaluate(
                "() => ['tm-train-url', 'tm-val-url', 'tm-model-search', 'tm-epochs', 'tm-imgsz', 'tm-3lc-project']"
                ".map(id => document.getElementById(id).value)"
            )
            # The preset's own Image Size stands over the model's.
            assert fields == [TRAIN, "", "resnet50.a1_in1k", "5", "288", "Pets"]

            started = _start(page)
            assert started["config_id"] == OLD_ID
            assert (started["project_config"]["id"], started["project_config"]["name"]) == (OLD_ID, OLD_CONFIG["name"])
            assert started["project_config"]["params"] == OLD_CONFIG["params"]
            assert page.errors == []


def test_save_as_writes_the_form_nested_and_a_start_names_the_new_preset(page: PluginPage) -> None:
    _choose(page, TRAIN, "classification")
    _type_model(page, "resnet50")
    page.set("#tm-epochs", "7")
    page.frame.click("#tm-presets-saveas")
    page.frame.fill("#tm-presets-name", "Pets, longer")
    page.frame.click("#tm-presets-save-btn")
    page.frame.wait_for_function(
        "() => document.getElementById('tm-presets-select').selectedOptions[0].textContent.startsWith('Pets, longer')"
    )

    (saved,) = [body for method, path, body in page.requests if (method, path) == ("POST", "/configs")]
    form = {
        "run_name": "",
        "project_name": "Pets",
        "model_name": "resnet50",
        "mode": "train",
        "task_type": "classification",
        "train_table_url": TRAIN,
        "val_table_url": "",
        "use_latest": False,
        "image_column": "image",
        "label_column": "label",
        "params": {**PAGE_PARAMS, "epochs": "7", "image_size": "256"},
    }
    assert saved == {**form, "id": "", "name": "Pets, longer", "created": "", "last_run": None}
    preset_id = page.frame.evaluate("() => document.getElementById('tm-presets-select').value")
    assert preset_id

    started = _start(page)
    assert started == {
        "config_id": preset_id,
        "project_name": "Pets",
        "project_config": {**form, "id": preset_id, "name": "Pets, longer"},
    }
