# Copyright 2026 3LC Inc.
# SPDX-License-Identifier: Apache-2.0
"""A timm job's plan: its tables, their columns and classes, the model and the project, decided before anything runs.

The check and the job plan the same way (:func:`plan_training`); the check answers with the plan's facts, and the
job makes what the plan says (:meth:`Plan.make`), reporting through its context as the trainer goes.
"""

from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from tlc_plugin_sdk.job_context import JobFailed
from tlc_plugin_sdk.request import TRY_AGAIN, Checked, RequestProblems
from tlc_plugin_sdk.shared.tables import open_table, table_label
from tlc_plugin_sdk.shared.url_utils import name_of

from tlc_plugin_timm.request import TimmRequest, TimmRun, used_in

if TYPE_CHECKING:
    from types import ModuleType

    from tlc_plugin_sdk.job_context import JobContext

logger = logging.getLogger(__name__)

#: The prefixes of a model timm reads from elsewhere than its own list: the Hugging Face Hub, or a folder.
SOURCES = ("hf-hub:", "hf_hub:", "local-dir:")
#: What a job that ran out of memory asks a person to do.
SMALLER = "lower Batch Size or Image Size"
#: The words a metric card gives each metric an epoch reports.
METRIC_LABELS = {
    "train_loss": "Training loss",
    "val_loss": "Validation loss",
    "val_acc": "Validation accuracy (%)",
    "train_acc": "Training accuracy (%)",
    "lr": "Learning rate",
}
#: The decimals a metric card shows.
METRIC_DECIMALS = 4


@dataclass
class Outcome:
    """What the trainer made: the run (``None`` when it made none), and, once training has ended, its metrics."""

    run: Any = None
    metrics: dict[str, int | float] = field(default_factory=dict)


@dataclass
class Plan:
    """What a job runs: the request, the opened tables, and what was found in them and in timm."""

    request: TimmRequest
    train: Any  #: The training table; its latest revision with ``use_latest``.
    val: Any | None  #: The validation table; ``None`` validates on the training table.
    image_column: str
    label_column: str  #: ``""`` when the training table has no labels.
    classes: list[str]  #: The class names by number; empty when only the label values count them.
    num_classes: int  #: 0 without labels.
    model_size: int | None  #: The model's own input size; ``None`` when timm's list doesn't know the model.
    weights: str  #: What the model starts from, in words; ``""`` for a check without a model.
    rows: int  #: The rows a training pass draws from (those of weight above 0 with Exclude Zero), or all.
    project: str  #: The 3LC project the run goes into; ``""`` when the table names none.

    def facts(self) -> dict[str, Any]:
        """What the check answers, for the page and the approval card; the model only once one is named."""
        if not self.label_column:
            task = "No labels: Collect only"
        elif self.classes:
            task = f"Classification, {self.num_classes} classes"
        else:
            task = f"Classification, {self.num_classes} classes, from the label values"
        facts: dict[str, Any] = {
            "task": task,
            "image column": self.image_column,
            "label column": self.label_column or "none",
            "train rows": self.rows,
            "validation rows": len(self.val) if self.val is not None else "the training table",
        }
        if self.request.model_name:
            trained_at = self.request.imgsz or self.model_size
            size = f", {trained_at}px" if trained_at else ""
            facts["model"] = f"{self.request.model_name}{size}, {self.weights}"
        if self.project:
            facts["project"] = self.project
        facts["run"] = self.request.run or "a new name"
        return facts

    def checked(self) -> Checked:
        """The check's answer: the facts, and for the page the class names and the training table's project."""
        project = str(getattr(self.train, "project_name", "") or "")
        return Checked(facts=self.facts(), page={"class_names": self.classes, "table_project": project})

    @property
    def doing(self) -> str:
        """What the job does, as its sentences start."""
        return "Collection" if self.request.mode == "collect" else "Training"

    def make(self, ctx: JobContext) -> None:
        """Train or collect as planned, reporting through ``ctx`` as the trainer goes.

        The run is the job's result and its ``run`` output as soon as the trainer makes it. A failure says what the
        run kept, then fails the job with a sentence: the trainer's own when it has one (its ``JobFailed``, raised as
        it is), else the plugin's, raised while handling the error, so that each failure carries the error it was
        worded from for the worker. A stop says what the run kept. A job that ends records on the run the request it
        ran (``3LC/form``), with the tables' resolved revisions.
        """
        from tlc_plugin_sdk.shared.naming import generate_name

        report = _Report(ctx, self)
        run_name = self.request.run or generate_name()
        report.started(run_name)
        try:
            from tlc_plugin_timm import trainer

            work = trainer.collect if self.request.mode == "collect" else trainer.train
            outcome = work(self, run_name, ctx.project_root_url, report.callbacks)
        except Exception as error:
            logger.exception("%s failed", self.doing)
            if report.run is not None:
                ctx.output("summary", self.summary(report, failed=True))
            if isinstance(error, JobFailed):
                raise
            if "out of memory" in str(error).lower():
                ctx.fail(f"{self.doing} ran out of memory: {SMALLER}")
            ctx.fail(f"{self.doing} failed: {TRY_AGAIN}")
        report.found(outcome.run)
        if ctx.cancelled:
            if report.run is not None:
                ctx.output("summary", self.summary(report, stopped=True))
            return
        ctx.progress(percent=100.0, label="Done")
        metrics = _finite(outcome.metrics)
        if report.run is not None:
            try:
                report.run.set_parameters({"3LC/form": self.form()})
            except Exception:
                logger.warning("Could not record the request on the run", exc_info=True)
            url = str(report.run.url)
            ctx.output("run", TimmRun(url=url, name=name_of(url), metrics=metrics))
        ctx.output("summary", self.summary(report, metrics))

    def form(self) -> dict[str, Any]:
        """The request the job ran, as the run records it: the fields its mode uses, on the tables' revisions."""
        form = self.request.model_dump(mode="json", exclude={"config_id"})
        form = {name: value for name, value in form.items() if used_in(name, form)}
        form["train_table_url"] = str(self.train.url)
        form["val_table_url"] = str(self.val.url) if self.val is not None else ""
        form["use_latest"] = False
        return form

    def summary(
        self,
        report: _Report,
        metrics: dict[str, int | float] | None = None,
        *,
        stopped: bool = False,
        failed: bool = False,
    ) -> dict[str, Any]:
        """The job's summary: what it trained or collected, or how far it got before a stop or a failure."""
        model, table = self.request.model_name, table_label(str(self.train.url))
        details: dict[str, Any] = {}
        if report.run is not None:
            details["run"] = name_of(str(report.run.url))
        if self.request.mode == "collect":
            if stopped or failed:
                message = f"Collection {'failed' if failed else 'stopped'}; the run keeps what it collected."
            else:
                val = table_label(str(self.val.url)) if self.val is not None else ""
                if self.request.collection_val_only and val:
                    on = val
                else:
                    on = f"{table} and {val}" if val else table
                message = f"Collected 3LC metrics with {model} on {on}."
        else:
            epochs, total = report.epochs, self.request.epochs
            details["epochs"] = f"{epochs} of {total}"
            ended = "failed" if failed else "stopped"
            if (stopped or failed) and epochs:
                message = f"Training {ended} after epoch {epochs} of {total}."
            elif stopped or failed:
                message = f"Training {ended} before its first epoch ended."
            else:
                length = f"{epochs} epoch{'' if epochs == 1 else 's'}"
                message = f"Trained {model} on {table} for {length}"
                if metrics and "best_val_acc" in metrics:
                    message += (
                        f": best validation accuracy {metrics['best_val_acc']:.1f}% at epoch {metrics['best_epoch']}"
                    )
                message += "."
        return {"message": message, "details": {**self.facts(), **details}}


def _finite(metrics: dict[str, Any]) -> dict[str, int | float]:
    """The numbers among ``metrics`` that JSON carries: a training that diverged reports NaN or infinite losses,
    which a job's outputs and metric cards can't hold."""
    return {
        name: value
        for name, value in metrics.items()
        if isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value)
    }


def load_timm() -> ModuleType:
    """timm, loaded on this worker.

    Raises:
        RequestProblems: When timm doesn't load here.

    """
    try:
        import timm
    except Exception as error:
        logger.warning("timm does not load: %s", error, exc_info=not isinstance(error, ImportError))
        msg = (
            "timm can't be loaded on this worker: install the plugin with its timm extra, and see the Compute "
            "Service's log"
        )
        raise RequestProblems.one(msg) from None
    return timm


def plan_training(request: TimmRequest, host_project: str = "") -> Plan:
    """What ``request`` runs: timm loaded, its tables opened, their columns and classes, the model and the project.

    Args:
        request: The validated request.
        host_project: The project the host names in the run body (``project_name``), which a request may not move
            the run away from; the check has none.

    Raises:
        RequestProblems: When timm can't load on this worker, a table or its latest revision can't be opened, the
            training table has no image column (or, to train, no labels or labels that can't be read), the
            validation table lacks the training table's columns, timm doesn't know the model, the model takes
            another image size, fewer rows than one batch would train, or the run would go into another project
            than the host's.

    """
    timm = load_timm()
    train = open_table(request.train_table_url, "train_table_url")
    val = open_table(request.val_table_url, "val_table_url") if request.val_table_url else None
    if request.use_latest:
        train = _latest(train, "train_table_url")
        val = _latest(val, "val_table_url") if val is not None else None
    image_column, label_column, classes = _columns(train, request)
    num_classes = len(classes) or (_counted(train, label_column) if label_column else 0)
    if val is not None:
        _has_columns(val, image_column, label_column)
    model_size, weights = _model(timm, request)
    rows = _rows(train, request) if request.mode == "train" else len(train)
    return Plan(
        request=request,
        train=train,
        val=val,
        image_column=image_column,
        label_column=label_column,
        classes=classes,
        num_classes=num_classes,
        model_size=model_size,
        weights=weights,
        rows=rows,
        project=_project(request, host_project, train),
    )


def _latest(table: Any, field: str) -> Any:
    try:
        return table.latest()
    except Exception as error:
        logger.info("Could not find the latest revision of %s: %s", table.url, error)
        msg = "Its latest revision can't be found: turn off Use the latest table revision, or choose another table"
        raise RequestProblems.one(msg, field) from None


def _columns(table: Any, request: TimmRequest) -> tuple[str, str, list[str]]:
    """The training table's image column, its label column (``""`` for none) and the class names its value map
    gives (empty for none)."""
    from tlc_plugin_sdk.shared.modality import detect_modality_from_table

    found = detect_modality_from_table(table)
    if not found.image_column:
        msg = "The table has no image column: choose a table of images"
        raise RequestProblems.one(msg, "train_table_url")
    label = found.label_column if found.modality == "classification" and found.label_column else ""
    if not label and request.mode == "train":
        msg = "Training needs a label column: choose Collect, or a table with labels"
        raise RequestProblems.one(msg, "mode")
    names = found.class_names if label else {}
    classes = [names[key] for key in sorted(names, key=lambda key: int(key) if key.isdigit() else math.inf)]
    return found.image_column, label, classes


def _counted(table: Any, label_column: str) -> int:
    """The classes of labels without a value map: the largest label and one."""
    try:
        return int(max(table.get_column_as_pyarrow_array(label_column).to_pylist())) + 1
    except Exception as error:
        logger.info("Could not read the labels of %s: %s", table.url, error)
        msg = "Its labels can't be read as class numbers: choose a table whose labels are"
        raise RequestProblems.one(msg, "train_table_url") from None


def _has_columns(table: Any, image_column: str, label_column: str) -> None:
    """Refuse a validation table without the training table's image and label columns."""
    missing = [column for column in (image_column, label_column) if column and column not in table.columns]
    if missing:
        named = f"column {missing[0]}" if len(missing) == 1 else f"columns {' and '.join(missing)}"
        msg = f"It lacks the training table's {named}: choose a table with them"
        raise RequestProblems.one(msg, "val_table_url")


def _model(timm: ModuleType, request: TimmRequest) -> tuple[int | None, str]:
    """The model's own input size (``None`` when timm's list doesn't know the model), and what it starts from;
    neither for a check without a model."""
    checkpoint = f"from {name_of(request.pretrained_model_url)}" if request.pretrained_model_url else ""
    name = request.model_name
    if not name:
        return None, ""
    if name.startswith(SOURCES):
        return None, checkpoint or "its own weights"
    if not timm.is_model(name):
        msg = "timm has no model of this name: pick one from the list, or name a Hugging Face Hub model (hf-hub:…)"
        raise RequestProblems.one(msg, "model_name")
    try:
        config = timm.models.get_pretrained_cfg(name)
    except Exception:
        architecture, _, tag = name.partition(".")
        msg = f"{architecture} has no pretrained weights tagged {tag}: pick one from the list"
        raise RequestProblems.one(msg, "model_name") from None
    size = config.input_size[-1] if config is not None and config.input_size else None
    if size and request.imgsz and request.imgsz != size and config.fixed_input_size:
        msg = f"{name} takes {size}px images only: leave Image Size empty, or give {size}"
        raise RequestProblems.one(msg, "imgsz")
    if checkpoint:
        return size, checkpoint
    has_weights = config is not None and any(
        getattr(config, source, None) for source in ("url", "hf_hub_id", "file", "state_dict")
    )
    return size, "timm's pretrained weights" if has_weights else "no pretrained weights: random start"


def _rows(table: Any, request: TimmRequest) -> int:
    """The rows a training pass draws from, refused when fewer than one batch: training uses whole batches."""
    rows = len(table)
    column = getattr(table, "weights_column_name", None) if request.exclude_zero_weight_training else None
    if column:
        rows = sum(1 for weight in table.get_column_as_pyarrow_array(column).to_pylist() if weight and weight > 0)
        if not rows:
            msg = "Every row has sample weight 0: turn off Exclude Zero (Train), or choose another table"
            raise RequestProblems.one(msg, "exclude_zero_weight_training")
    if not rows:
        msg = "The table has no rows: choose another table"
        raise RequestProblems.one(msg, "train_table_url")
    if rows < request.batch:
        msg = (
            f"The training table has {rows} rows to train on, fewer than one batch: lower Batch Size to {rows} or less"
        )
        raise RequestProblems.one(msg, "batch")
    return rows


def _project(request: TimmRequest, host_project: str, train: Any) -> str:
    """The request's project, else the train table's, as the check shows it; the host's for a table in none.

    The host names a project when it authorized the job for one (a temporary GPU, whose tables are in it): a request
    that names another is refused, so the run never goes elsewhere. A project the host fills in for a request that
    names none, such as the one a page was opened from, leaves the run in its table's project.
    """
    if host_project and request.project and request.project != host_project:
        msg = f"This job may write only to the project {host_project}: leave project empty, or give {host_project}"
        raise RequestProblems.one(msg, "project")
    return request.project or str(getattr(train, "project_name", "") or "") or host_project


class _Report:
    """What the trainer tells the job, reported through ``ctx`` as it comes: the run, progress, metrics and lines.

    The job list draws them: progress with its timing, a metric card per epoch metric, and the latest line.
    """

    def __init__(self, ctx: JobContext, plan: Plan) -> None:
        self.ctx = ctx
        self.plan = plan
        self.run: Any = None
        self.epochs = 0  #: The epochs ended so far.
        self._started = self._epoch_started = time.monotonic()
        self._epoch_times: list[float] = []
        self.callbacks = {
            "on_run": self.found,
            "on_status": self.status,
            "on_epoch": self.epoch,
            "is_cancelled": lambda: ctx.cancelled,
        }

    def started(self, run_name: str) -> None:
        """The job has started, and names the run it makes."""
        self.status(f"Run name: {run_name}")

    def found(self, run: Any) -> None:
        """The trainer's run: the job's result and its ``run`` output, the first time it is seen.

        The host names a job after the run its result opens, so the job then gives its title again, with the run's
        name in it: the preset's name, the model and the mode stay on the job's card.
        """
        if run is None or (self.run is not None and str(self.run.url) == str(run.url)):
            return
        self.run = run
        url = str(run.url)
        self.ctx.result(url)
        self.ctx.output("run", TimmRun(url=url, name=name_of(url)))
        named = self.plan.request.model_copy(update={"run": name_of(url)})
        self.ctx.output("title", named.title()[:200])

    def status(self, message: str) -> None:
        """A line of what the trainer is doing; collecting metrics is the progress's label at its end."""
        self.ctx.log(message)
        if "Collecting" in message or "Reducing" in message:
            self.ctx.progress(percent=100.0, label="Collecting metrics")

    def epoch(self, epoch: int, total: int, metrics: dict[str, Any]) -> None:
        """A batch (its metrics carry a ``phase``) or an epoch's end, with the epoch's metrics."""
        from tlc_plugin_sdk.shared.generic_job import epoch_progress

        phase = metrics.get("phase")
        if phase is None:
            now = time.monotonic()
            self._epoch_times.append(now - self._epoch_started)
            self._epoch_started = now
            self.epochs = epoch
            for name, value in _finite(metrics).items():
                self.ctx.metric(METRIC_LABELS.get(name, name), round(float(value), METRIC_DECIMALS))
        timing = self._timing(epoch, total)
        # The bar follows the training batches; validation counts its own batches from 0 to 1, so it holds the bar
        # at the epoch's end and names itself in the label.
        progress = {
            "epoch": epoch,
            "total_epochs": total,
            "batch_frac": metrics.get("batch_frac", 1.0) if phase == "train" else 1.0,
            "phase": "Validating" if phase == "val" else "",
            "timing": timing,
        }
        generic = epoch_progress(progress, step_label="epoch")
        if generic:
            self.ctx.progress(
                percent=float(generic.get("percent", 0)),
                label=str(generic.get("label", "")),
                timing=generic.get("timing"),
            )

    def _timing(self, epoch: int, total: int) -> dict[str, Any]:
        timing: dict[str, Any] = {"elapsed_s": round(time.monotonic() - self._started, 1)}
        if self._epoch_times:
            average = sum(self._epoch_times) / len(self._epoch_times)
            timing["avg_epoch_s"] = round(average, 1)
            timing["eta_s"] = round(average * (total - epoch), 1) if total > epoch else 0
        return timing
