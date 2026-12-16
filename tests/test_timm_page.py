# Copyright 2026 3LC Inc.
# SPDX-License-Identifier: Apache-2.0
"""The page in a browser, on the packaged runtime: its fields are the request model's, it draws what the check found
and hides the fields Collect doesn't use, a refusal waits on its field, the body it starts is the model's with the
job's title, and its presets, kept form and launched tables fill the form."""

from __future__ import annotations

import json
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from conftest import PARAMS_0_2_6, PLUGIN_DIR, TRAIN, TRAIN_ONLY, VAL, Table, Trainer, page_body
from tlc_plugin_sdk.harness import PluginHarness, request_page_problems
from tlc_plugin_sdk.page_harness import PluginPage, open_page
from tlc_plugin_sdk.request import validate_request

from tlc_plugin_timm import model_registry, routes
from tlc_plugin_timm.request import TimmRequest

START = "Start timm"
UNLABELLED = TRAIN.replace("/train", "/unlabelled")
# The preset bar has its list, and has opened the form on a draft or the defaults.
PRESETS = "() => !document.getElementById('timm-presets-select').disabled"
READY = "() => !document.querySelector('[data-start]').disabled"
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
# A model's details, from /models/{name}/info.
INFO = {"input_size": [3, 256, 256], "image_size": 256, "num_features": 512, "num_params_m": 11.7}
INFO_LINE = "11.7M parameters · 256px · 512-dimensional embeddings"
SHOWN = """() => ({
  task: document.getElementById('timm-task').hidden ? '' : document.getElementById('timm-task').textContent,
  classes: document.getElementById('timm-classes').textContent,
  data: document.getElementById('timm-data-facts').textContent,
  model: document.getElementById('timm-model-facts').textContent,
  info: document.getElementById('timm-model-info').textContent,
  hidden: [...document.querySelectorAll('[data-modes]')].filter(el => el.hidden)
    .flatMap(el => [...el.querySelectorAll('[name]')].map(field => field.name)),
  mode: [...document.querySelectorAll('#timm-mode-buttons [aria-pressed=true]')].map(button => button.textContent),
  help: document.getElementById('timm-mode-help').textContent,
  host: [document.querySelector('[name=project_name]').value, document.querySelector('[name=title]').value],
})"""
# The Model field's suggestions: each option's group, name and hint, which the Hub draws as its list.
OPTIONS = """() => [...document.querySelectorAll('#timm-models option')].map(option =>
  [option.dataset.group, option.value, option.getAttribute('label') || ''])"""
LISTED = "() => !document.getElementById('timm-models').hasAttribute('aria-busy')"
FAILED = "() => !document.getElementById('timm-models-failed').hidden"


def _model_info(name: str) -> dict[str, Any]:
    """``/models/{name}/info``: what the route answers for a name timm can't build."""
    if name not in {model["name"] for model in MODELS} | {"resnet18", "resnet50"}:
        return {"name": name, "error": "timm can't build a model of this name"}
    return {"name": name, **INFO}


def _drawn(text: str) -> str:
    """Wait for: the model's facts line says ``text``."""
    return f"() => document.getElementById('timm-model-facts').textContent === {json.dumps(text)}"


def _refused(sentence: str) -> str:
    """Wait for: Start waits for ``sentence``."""
    return f"() => document.querySelector('[data-start]').title === {json.dumps(sentence)}"


def _info(text: str) -> str:
    """Wait for: the model's details under its field say ``text``."""
    return f"() => document.getElementById('timm-model-info').textContent === {json.dumps(text)}"


@pytest.fixture
def harness(trainer: Trainer, presets: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[PluginHarness]:
    # The picker's routes read timm: their answers are faked.
    monkeypatch.setattr(routes, "list_models", lambda: MODELS)
    monkeypatch.setattr(routes, "get_model_info", _model_info)
    trainer.tables[UNLABELLED] = Table(UNLABELLED, columns=["image"], classes=[])
    with PluginHarness.from_manifest(PLUGIN_DIR, config_root=presets) as harnessed:
        yield harnessed


@pytest.fixture
def page(harness: PluginHarness) -> Iterator[PluginPage]:
    with open_page(harness) as opened:
        opened.frame.wait_for_function(PRESETS)
        yield opened
        assert opened.errors == []


def _shown(page: PluginPage) -> dict[str, Any]:
    shown: dict[str, Any] = page.frame.evaluate(SHOWN)
    return shown


def _ready(page: PluginPage, table: str = TRAIN, model: str = "resnet18") -> None:
    """Choose the train table and type the model, and wait until the check has drawn them."""
    page.set("#timm-train-table", table)
    page.set("#timm-model", model)
    page.frame.wait_for_function(READY)


def _start(page: PluginPage) -> dict[str, Any]:
    """Press Start; return the body of the job it started."""
    before = len(page.started())
    page.frame.click("[data-start]")
    page.frame.wait_for_function(READY)
    assert len(page.started()) == before + 1
    return dict(page.started()[-1])


def test_the_page_and_the_tool_are_the_request_model() -> None:
    assert request_page_problems(PLUGIN_DIR) == []


def test_the_page_lists_its_jobs_under_the_form_and_its_help_under_them() -> None:
    html = (PLUGIN_DIR / "ui.html").read_text(encoding="utf-8")
    assert html.index('class="plugin-page-heading"') < html.index('aria-label="Hugging Face"') < html.index("</h1>")
    assert html.index("data-start") < html.index('<tlc-job-list heading="timm jobs">')
    assert html.index("</tlc-job-list>") < html.index('<details class="plugin-help">')
    # The job list is the page's only view of its jobs: their progress, metrics, Open and Stop.
    for gone in ("Job status", "tm-log", "socket", "/detect-task", "PluginJobs"):
        assert gone not in html


def test_before_a_train_table_start_says_what_it_needs(page: PluginPage) -> None:
    waits = f"Choose a table to enable {START}."
    assert page.start_button() == (True, waits, waits)
    shown = _shown(page)
    assert (shown["task"], shown["classes"], shown["data"], shown["model"], shown["info"]) == ("", "", "", "", "")
    assert (shown["mode"], shown["help"]) == (
        ["Train"],
        "Fine-tune the model, then collect 3LC metrics with its best epoch.",
    )
    assert shown["hidden"] == []
    swap = page.frame.evaluate(
        "() => [document.getElementById('timm-swap').disabled, document.getElementById('timm-swap').title]"
    )
    assert swap == [True, "Nothing to swap: both table fields are empty."]
    assert ("GET", "/models", None) in page.requests

    page.set("#timm-train-table", TRAIN)
    waits = f"Choose a model to enable {START}."
    assert page.start_button() == (True, waits, waits)
    assert page.started() == []


def test_a_table_shows_its_task_and_columns_before_a_model_is_chosen(page: PluginPage) -> None:
    page.set("#timm-train-table", TRAIN, answered=True)
    assert page.checked()[-1]["model_name"] == ""
    shown = _shown(page)
    assert (shown["task"], shown["classes"]) == ("Classification, 3 classes", "cat, dog, bird")
    assert shown["data"] == "Images: image · Labels: label · 48 training rows, validating on the training table."
    assert (shown["model"], shown["host"]) == ("", ["Pets", ""])
    # Start waits for the model in the runtime's words, not the check's.
    waits = f"Choose a model to enable {START}."
    assert page.start_button() == (True, waits, waits)

    page.set("#timm-model", "resnet18")
    page.frame.wait_for_function(_drawn("Model: resnet18, 224px, timm's pretrained weights."))
    assert page.start_button() == (False, "", "")

    # A refusal that isn't the model's draws nothing.
    page.set("#timm-model", "")
    page.set("#timm-train-table", UNLABELLED, answered=True)
    shown = _shown(page)
    assert (shown["task"], shown["data"], shown["model"]) == ("", "", "")
    assert page.start_button() == (True, waits, waits)


def test_a_table_shows_its_task_classes_columns_and_rows_and_the_model_the_size_it_trains_at(
    page: PluginPage,
) -> None:
    _ready(page)
    shown = _shown(page)
    assert (shown["task"], shown["classes"]) == ("Classification, 3 classes", "cat, dog, bird")
    assert shown["data"] == "Images: image · Labels: label · 48 training rows, validating on the training table."
    assert shown["model"] == "Model: resnet18, 224px, timm's pretrained weights."
    assert shown["host"] == ["Pets", ""], "the title is the start's"
    assert page.start_button() == (False, "", "")

    page.set("#timm-val-table", VAL)
    page.set("#timm-imgsz", "64")
    page.frame.wait_for_function(_drawn("Model: resnet18, 64px, timm's pretrained weights."))
    assert _shown(page)["data"].endswith("48 training rows, 48 validation rows.")


def test_a_table_without_labels_waits_on_mode_until_collect(page: PluginPage) -> None:
    page.set("#timm-train-table", UNLABELLED)
    page.set("#timm-model", "resnet18")
    refused = "Mode: Training needs a label column: choose Collect, or a table with labels"
    page.frame.wait_for_function(_refused(refused))
    assert page.start_button() == (True, refused, refused)
    assert _shown(page)["model"] == "", "nothing drawn of a refused form"

    page.frame.click("#timm-mode-buttons [data-mode=collect]")
    page.frame.wait_for_function(READY)
    shown = _shown(page)
    assert (shown["task"], shown["classes"]) == ("No labels: Collect only", "")
    assert shown["data"].startswith("Images: image · Labels: none · ")
    assert (shown["mode"], shown["help"]) == (
        ["Collect"],
        "Collect 3LC metrics with the model as it is, without training.",
    )


@pytest.mark.parametrize(
    ("field", "value", "refused"),
    [
        (
            "#timm-batch",
            "64",
            "Batch Size: The training table has 48 rows to train on, fewer than one batch: lower Batch Size to 48 "
            "or less",
        ),
        ("#timm-batch", "600", "Batch Size: Value must be less than or equal to 512."),
        (
            "#timm-model",
            "vit_small_patch16_384.augreg_in21k",
            "Image Size: vit_small_patch16_384.augreg_in21k takes 384px images only: leave Image Size empty, or "
            "give 384",
        ),
        (
            "#timm-model",
            "no_such_model",
            "Model: timm has no model of this name: pick one from the list, or name a Hugging Face Hub model "
            "(hf-hub:…)",
        ),
    ],
)
def test_a_refusal_waits_on_its_field(page: PluginPage, field: str, value: str, refused: str) -> None:
    _ready(page)
    page.set("#timm-imgsz", "224")
    page.set(field, value)
    page.frame.wait_for_function(_refused(refused))
    assert page.start_button() == (True, refused, refused)


def test_collect_hides_the_fields_only_training_uses_and_starts_without_them(page: PluginPage) -> None:
    _ready(page)
    page.set("#timm-epochs", "3")
    page.frame.click("#timm-mode-buttons [data-mode=collect]")
    page.frame.wait_for_function(READY)
    assert sorted(_shown(page)["hidden"]) == sorted(TRAIN_ONLY)
    assert _start(page) == page_body(mode="collect", title="pets/train · resnet18 · Collect")

    # What was typed in them comes back with Train.
    page.frame.click("#timm-mode-buttons [data-mode=train]")
    page.frame.wait_for_function(READY)
    assert _shown(page)["hidden"] == []
    assert _start(page)["epochs"] == 3


def test_start_sends_the_model_s_body_with_the_project_and_the_job_s_title(
    harness: PluginHarness, page: PluginPage
) -> None:
    _ready(page)
    started = _start(page)
    assert started == page_body()
    assert validate_request(TimmRequest, started) == TimmRequest(train_table_url=TRAIN, model_name="resnet18")
    assert _shown(page)["host"] == ["Pets", ""], "without a preset the runtime sends the check's title"

    # A typed project and run name are the run's, and the title names the run.
    page.set("#timm-project", "Breeds")
    page.set("#timm-run", "first")
    page.frame.wait_for_function(READY)
    started = _start(page)
    assert (started["project"], started["run"]) == ("Breeds", "first")
    assert (started["project_name"], started["title"]) == ("Breeds", "first · resnet18")

    # The body runs as the job's.
    events = harness.run_job({**page_body(), "epochs": 1, "project_root_url": "s3://bucket/root"})
    assert events[-1] == {"event": "done", "status": "completed", "job_id": "job-1"}


def test_a_start_compute_refuses_is_said_and_start_is_ready_again(harness: PluginHarness) -> None:
    refusal = "The Compute Service has no GPU for this job"
    with open_page(harness, run_answer={"error": refusal}) as page:
        page.frame.wait_for_function(PRESETS)
        _ready(page)
        page.frame.click("[data-start]")
        page.hub.wait_for_function("() => window.toasts.length > 0")
        assert page.toasts() == [(refusal, "error")]
        page.frame.wait_for_function(READY)
        assert page.errors == []


def test_the_model_field_suggests_popular_models_first_and_says_the_picked_model_s_size(page: PluginPage) -> None:
    page.frame.wait_for_function(LISTED)
    assert page.frame.evaluate("document.getElementById('timm-model').getAttribute('list')") == "timm-models"
    assert page.frame.evaluate(OPTIONS) == [
        ["Popular", "resnet50.a1_in1k", "224px · ImageNet-1k"],
        ["Popular", "vit_small_patch16_224.augreg_in21k", "224px · ImageNet-21k"],
        ["convnext", "convnext_atto.d2_in1k", "288px"],
        ["resnet", "resnet18.a1_in1k", "224px · ImageNet-1k"],
    ]
    assert not page.frame.evaluate(FAILED)

    # A pick from the list writes the name and fires input and change, as this does.
    page.set("#timm-model", "vit_small_patch16_224.augreg_in21k")
    page.frame.wait_for_function(_info(INFO_LINE))
    picked = page.frame.evaluate("""() => [document.getElementById('timm-imgsz').value,
      document.getElementById('timm-imgsz').placeholder]""")
    # The model's own size is Image Size's placeholder: an empty Image Size trains at it.
    assert picked == ["", "256, the model's own"]

    # A name timm can't build says nothing here: the check says why Start waits.
    page.set("#timm-model", "no_such_model")
    page.frame.wait_for_function(_info(""))
    assert page.frame.evaluate("() => document.getElementById('timm-imgsz').placeholder") == "The model's own"


def test_a_model_list_that_did_not_load_says_so_and_the_field_asks_again(
    harness: PluginHarness, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The route lists timm's models as it does on a worker; timm's listing fails twice.
    asked: list[str] = []

    def list_models(*, pretrained: bool) -> list[str]:
        asked.append("models")
        if len(asked) < 3:
            message = "the hub cache could not be read"
            raise RuntimeError(message)
        return [model["name"] for model in MODELS]

    timm = sys.modules["timm"]
    monkeypatch.setattr(timm, "list_models", list_models, raising=False)
    monkeypatch.setattr(timm, "get_pretrained_cfg", lambda name: None, raising=False)
    monkeypatch.setattr(model_registry, "_models_cache", None)
    monkeypatch.setattr(routes, "list_models", model_registry.list_models)
    with open_page(harness) as page:
        page.frame.wait_for_function(FAILED)
        assert page.frame.evaluate(LISTED), "the list stops saying Loading…"
        assert page.frame.evaluate(OPTIONS) == []

        # Focus asks again; a click on the field it is in asks again after that fails too.
        page.frame.focus("#timm-model")
        page.frame.wait_for_function(FAILED)
        assert asked == ["models", "models"]
        page.frame.click("#timm-model")
        page.frame.wait_for_function(f"() => ({OPTIONS})().length === {len(MODELS)}")
        assert not page.frame.evaluate(FAILED)
        assert asked == ["models", "models", "models"]


def test_the_host_s_project_is_the_typed_one_else_the_train_table_s(page: PluginPage) -> None:
    page.set("#timm-project", "Breeds")
    _ready(page)
    assert _shown(page)["host"][0] == "Breeds"
    page.set("#timm-project", "")
    assert _shown(page)["host"][0] == "Pets"


def test_swap_trades_the_two_tables(page: PluginPage) -> None:
    page.set("#timm-train-table", TRAIN)
    page.frame.click("#timm-swap")
    tables = page.frame.evaluate(
        "() => [document.getElementById('timm-train-table').value, document.getElementById('timm-val-table').value]"
    )
    assert tables == ["", TRAIN]
    assert page.start_button()[1] == f"Choose a table to enable {START}."


def test_a_page_opened_for_two_tables_trains_on_the_first_and_validates_on_the_second(harness: PluginHarness) -> None:
    context = {"resourceType": "table", "resourceUrls": [TRAIN, VAL]}
    with open_page(harness, context=context) as page:
        page.frame.wait_for_function(PRESETS)
        # Opened from a table, the page shows what the check finds in it before a model is picked.
        page.frame.wait_for_function("() => document.getElementById('timm-data-facts').textContent")
        assert _shown(page)["data"].endswith("48 training rows, 48 validation rows.")
        assert page.checked()[-1]["val_table_url"] == VAL
        page.set("#timm-model", "resnet18")
        page.frame.wait_for_function(READY)
        assert page.errors == []


# Whether Reset shows: "hidden" while the form is as the page started.
RESET = "() => document.querySelector('.plugin-page-reset').style.visibility"
# The preset bar's drafts in this browser: the train table of each.
DRAFTS = """() => Object.keys(localStorage).filter(key => key.startsWith('tlc-preset-draft:'))
  .map(key => JSON.parse(localStorage.getItem(key)).values.train_table_url)"""


def test_a_kept_page_keeps_its_form_and_reset_drops_the_draft(harness: PluginHarness) -> None:
    with open_page(harness, capabilities=["keep"]) as page:
        page.frame.wait_for_function(PRESETS)
        assert page.frame.evaluate(RESET) == "hidden", "a page as it started"
        page.set("#timm-train-table", TRAIN)
        page.set("#timm-model", "resnet50")
        page.frame.click("#timm-mode-buttons [data-mode=collect]")
        page.set("#timm-run", "kept")
        page.hub.wait_for_function("() => window.kept && window.kept.run === 'kept'")
        kept = page.kept()
        assert kept is not None
        assert {key: kept[key] for key in ("train_table_url", "model_name", "mode", "run")} == {
            "train_table_url": TRAIN,
            "model_name": "resnet50",
            "mode": "collect",
            "run": "kept",
        }
        assert page.frame.evaluate(RESET) == ""
        page.frame.wait_for_function(f"() => ({DRAFTS})().length")
        assert page.frame.evaluate(DRAFTS) == [TRAIN]

        page.frame.click(".plugin-page-reset")
        assert page.frame.evaluate(DRAFTS) == [], "Reset starts the page over, not on its draft"
        assert page.errors == []

    # Opened again for a table, the kept form stands over the launched one.
    context = {"resourceType": "table", "resourceUrls": [VAL]}
    with open_page(harness, context=context, capabilities=["keep"], state=kept) as page:
        page.frame.wait_for_function(PRESETS)
        page.frame.wait_for_function(READY)
        shown = _shown(page)
        assert (shown["mode"], sorted(shown["hidden"])) == (["Collect"], sorted(TRAIN_ONLY))
        fields = "() => ['timm-train-table', 'timm-model'].map(id => document.getElementById(id).value)"
        assert page.frame.evaluate(fields) == [TRAIN, "resnet50"]
        page.frame.wait_for_function(_info(INFO_LINE))
        assert page.frame.evaluate("() => document.getElementById('timm-presets-select').value") == "__custom__", (
            "the preset bar opened on the form as it came back: the defaults, changed"
        )
        assert page.errors == []


OLD_ID = "6f1d8c1e-0d0f-4d55-9a4e-3f2b8b0a7c11"
# A preset 0.2.6 saved: its form with its numbers as text, by that page's names.
OLD_PRESET: dict[str, Any] = {
    "id": OLD_ID,
    "name": "Pets baseline",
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
    "params": {**PARAMS_0_2_6, "epochs": "5", "image_size": "", "batch_size": "16"},
    "created": "2026-09-01T10:00:00+00:00",
    "last_run": None,
}


def test_a_preset_0_2_6_saved_fills_the_form_and_the_job_names_it_once_while_unchanged(
    harness: PluginHarness, presets: Path
) -> None:
    store = presets / "timm"
    store.mkdir(parents=True)
    (store / f"{OLD_ID}.json").write_text(json.dumps(OLD_PRESET))
    with open_page(harness) as page:
        page.frame.wait_for_function(PRESETS)
        options = page.frame.evaluate(
            "() => [...document.getElementById('timm-presets-select').options].map(o => [o.value, o.textContent])"
        )
        assert [OLD_ID, "Pets baseline — resnet50.a1_in1k"] in [[value, text[:32]] for value, text in options]
        page.frame.select_option("#timm-presets-select", OLD_ID)
        page.frame.wait_for_function(_drawn("Model: resnet50.a1_in1k, 224px, timm's pretrained weights."))
        first = _start(page)
        assert first == page_body(
            model_name="resnet50.a1_in1k",
            epochs=5,
            batch=16,
            project="Pets",
            project_name="Pets",
            config_id=OLD_ID,
            title="Pets baseline · pets/train · resnet50.a1_in1k",
        )
        assert page.frame.evaluate("() => document.getElementById('timm-config-id').value") == ""

        page.set("#timm-epochs", "4")
        page.frame.wait_for_function(READY)
        edited = _start(page)
        assert (edited["epochs"], edited["config_id"], edited["title"]) == (4, "", "pets/train · resnet50.a1_in1k"), (
            "a changed form: the check's title, which the runtime sends"
        )
        assert _shown(page)["host"][1] == "", "the preset's title isn't left behind"
        assert page.errors == []


def test_save_as_posts_the_form_flat_and_a_start_names_the_new_preset(page: PluginPage) -> None:
    _ready(page, model="resnet50")
    page.set("#timm-epochs", "7")
    page.frame.click("#timm-presets-saveas")
    page.frame.fill("#timm-presets-name", "Pets, longer")
    page.frame.click("#timm-presets-save-btn")
    page.frame.wait_for_function(
        "() => document.getElementById('timm-presets-select').selectedOptions[0].textContent.startsWith('Pets, longer')"
    )
    (saved,) = [body for method, path, body in page.requests if (method, path) == ("POST", "/configs")]
    form = page_body(model_name="resnet50", epochs=7)
    for host in ("config_id", "project_name", "title"):
        del form[host]
    assert saved == {**form, "id": "", "name": "Pets, longer", "created": "", "last_run": None}
    preset_id = page.frame.evaluate("() => document.getElementById('timm-presets-select').value")

    started = _start(page)
    assert (started["config_id"], started["title"]) == (preset_id, "Pets, longer · pets/train · resnet50")
