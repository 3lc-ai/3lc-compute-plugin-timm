# Copyright 2026 3LC Inc.
# SPDX-License-Identifier: Apache-2.0
"""timm training and collection: a PyTorch training loop on a plan's tables, writing to a 3LC run."""

from __future__ import annotations

import copy
import gc
import io
import logging
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F  # noqa: N812  (PyTorch's conventional alias)
from tlc_plugin_sdk.job_context import JobFailed
from tlc_plugin_sdk.shared.url_utils import normalize_url
from torch.utils.data import DataLoader, Dataset

if TYPE_CHECKING:
    from tlc_plugin_timm.plan import Outcome, Plan

logger = logging.getLogger(__name__)

# The warmup ramps the learning rate linearly from this fraction of it to the full rate.
WARMUP_START_FACTOR = 0.1
# Scheduler "Plateau" multiplies the rate by this factor once the validation loss has not fallen for this many
# epochs (ReduceLROnPlateau's defaults, which timm's plateau scheduler shares).
PLATEAU_FACTOR = 0.1
PLATEAU_PATIENCE = 10


class _SampleTransform:
    """Picklable transform mapping table samples to (tensor, label) tuples.

    Used with `Table.with_transform()` to build a `TableView` for DataLoaders.
    Must be a top-level class (not a closure) so it can be pickled by
    DataLoader workers when `num_workers > 0`.

    Args:
        transform: torchvision/timm transform to apply to images.
        image_column: Column name for image paths.
        label_column: Column name for labels (empty string for feature extraction).

    """

    def __init__(self, transform: Any, image_column: str, label_column: str) -> None:
        self.transform = transform
        self.image_column = image_column
        self.label_column = label_column

    def __call__(self, sample: Any) -> Any:
        if isinstance(sample, dict):
            image = _as_rgb_image(sample[self.image_column])
            label = sample.get(self.label_column, 0) if self.label_column else 0
        else:
            image = _as_rgb_image(sample[0])
            label = sample[1] if len(sample) > 1 else 0
        return self.transform(image), int(label)


def _as_rgb_image(value: Any) -> Any:
    """Convert a sample-view image value to an RGB PIL image.

    The sample view yields a decoded PIL image for pil-backed image columns
    and an (absolutized) path string for url-backed ones — handle both. Paths
    are opened via the shared helper so cloud and aliased paths work.

    Top-level function (not a method or closure) so ``_SampleTransform`` stays
    picklable for DataLoader workers.
    """
    from PIL import Image

    if isinstance(value, Image.Image):
        return value.convert("RGB")

    from tlc_plugin_sdk.shared.images import load_image

    return load_image(str(value))


@dataclass
class _Setup:
    """What training and collection both start from: the model on its device, and the tables as it reads them.

    Attributes:
        model: The model, with its classifier for the plan's classes (none without labels).
        device: Where it runs.
        data_config: timm's input settings for the model, at the request's image size when one is given.
        evaluated: The training table through the evaluation transform (no augmentation).
        validated: The validation table through it; the training table's view when there is none.
    """

    model: nn.Module
    device: torch.device
    data_config: dict[str, Any]
    evaluated: Any
    validated: Any


def _setup(plan: Plan, on_status: Callable[[str], None], *, training: bool) -> _Setup:
    import timm.data

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    on_status(f"Device: {device}")
    model = _model(plan, on_status, training=training).to(device)
    on_status(f"Model loaded: {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M parameters")
    data_config = timm.data.resolve_data_config(model.pretrained_cfg)
    if plan.request.imgsz:
        data_config["input_size"] = (3, plan.request.imgsz, plan.request.imgsz)
    evaluation = timm.data.create_transform(**data_config, is_training=False)
    columns = (plan.image_column, plan.label_column)
    # A view doesn't change its table, so the views share the tables the plan opened.
    evaluated = plan.train.with_transform(_SampleTransform(evaluation, *columns))
    validated = plan.val.with_transform(_SampleTransform(evaluation, *columns)) if plan.val is not None else evaluated
    return _Setup(model, device, data_config, evaluated, validated)


def _model(plan: Plan, on_status: Callable[[str], None], *, training: bool) -> nn.Module:
    """The model with a classifier for the plan's classes, from timm's pretrained weights or the checkpoint.

    Training starts a new classifier for a checkpoint whose classifier has another class count; collection, which
    would predict with a classifier never trained, needs the checkpoint's to be for the plan's classes.

    Raises:
        JobFailed: When the checkpoint's weights don't fit the model, in the plugin's words; torch's are its cause.

    """
    import timm

    request = plan.request
    on_status(f"Creating model: {request.model_name} (num_classes={plan.num_classes})")
    # normalize_url expands a typed ``~`` (protocol URLs and alias tokens pass through untouched); without it a tilde
    # path reaches torch.load as it is and fails.
    checkpoint = normalize_url(request.pretrained_model_url)
    if not checkpoint:
        return timm.create_model(request.model_name, pretrained=True, num_classes=plan.num_classes)
    on_status(f"Loading pretrained weights from: {checkpoint}")
    source = _checkpoint_source(checkpoint)
    model = timm.create_model(request.model_name, pretrained=False, num_classes=plan.num_classes)
    state = torch.load(source, map_location="cpu", weights_only=True)
    # A raw state dict, or one wrapped by the program that saved it.
    if "state_dict" in state:
        state = state["state_dict"]
    elif "model" in state:
        state = state["model"]
    if training:
        state = _without_mismatched_classifier(model, state, on_status)
    try:
        model.load_state_dict(state, strict=False)
    except RuntimeError as error:
        # What training doesn't fit is another architecture's weights; collection keeps the checkpoint's classifier.
        fits = request.model_name
        if not training and plan.num_classes:
            fits += f" for {plan.num_classes} classes"
        msg = (
            f"The checkpoint {checkpoint} doesn't fit {fits}: set Model to the model it was trained as, or "
            "Pretrained Model URL to one that fits"
        )
        raise JobFailed(msg) from error
    on_status("Loaded pretrained weights successfully")
    return model


def _checkpoint_source(checkpoint: str) -> str | io.BytesIO:
    """What ``torch.load`` reads the checkpoint from: a local file by its path; anything else 3LC reads (a bucket, an
    alias to one, a URL) as the bytes 3LC reads there.

    Raises:
        JobFailed: When 3LC can't read it, in the plugin's words; the log has the cause.

    """
    import tlc

    try:
        resolved = str(tlc.Url(checkpoint).to_absolute())
    except Exception:
        logger.debug("Could not resolve %s as a 3LC URL", checkpoint, exc_info=True)
        resolved = checkpoint
    if Path(resolved).is_file():
        return resolved
    try:
        return io.BytesIO(tlc.Url(checkpoint).read_bytes())
    except Exception as error:
        logger.warning("Could not read the checkpoint %s", checkpoint, exc_info=True)
        msg = f"The checkpoint {checkpoint} can't be read: check Pretrained Model URL, and that this worker can read it"
        raise JobFailed(msg) from error


def _init_run(plan: Plan, run_name: str, root_url: str, doing: str, callbacks: dict[str, Any]) -> Any:
    """The 3LC run the job writes to, reported through ``on_run`` once made; a run that can't be made fails it."""
    import tlc

    run = tlc.init(
        project_name=plan.project or None,
        root_url=root_url.strip() or None,
        run_name=run_name.strip() or None,
        description=f"timm {plan.request.model_name} {doing}",
    )
    callbacks.get("on_run", lambda made: None)(run)
    on_status = callbacks.get("on_status", lambda message: None)
    on_status(f"3LC Run created: {run_name}")
    on_status(f"Run URL: {run.url}")
    return run


def train(plan: Plan, run_name: str, root_url: str, callbacks: dict[str, Any]) -> Outcome:
    """Train the plan's model on its tables, collect per-sample metrics with the best epoch's model, and keep both.

    Args:
        plan: What to train, on which tables, into which project.
        run_name: The run's name; empty leaves it to tlc.
        root_url: The project root the run goes under; empty leaves it to tlc.
        callbacks: ``on_run`` (the run, once made), ``on_epoch`` (each reported batch and each epoch's end),
            ``on_status`` (a line of what it does) and ``is_cancelled``.

    Returns:
        The run, and once an epoch has ended the best validation accuracy, its epoch and the last losses.

    """
    import timm.data
    import tlc
    import torchvision.transforms

    from tlc_plugin_timm.plan import Outcome

    request = plan.request
    on_epoch = callbacks.get("on_epoch", lambda *a: None)
    on_status = callbacks.get("on_status", lambda m: None)
    is_cancelled = callbacks.get("is_cancelled", lambda: False)
    epochs = request.epochs

    setup = _setup(plan, on_status, training=True)
    model, device = setup.model, setup.device
    if plan.val is None:
        on_status("No validation table — using train table for validation.")

    # timm's transforms have no TrivialAugment policy, so torchvision's takes the place timm gives its own
    # policies: after the crop and flip, before the tensor steps, and with no colour jitter.
    trivial_augment = request.auto_augment == "trivialaugment"
    train_transform = timm.data.create_transform(
        **setup.data_config,
        is_training=True,
        auto_augment=None if trivial_augment else request.auto_augment or None,
        re_prob=request.erasing,
        hflip=0.5 if request.hflip else 0.0,
        color_jitter=0.4 if request.color_jitter and not trivial_augment else 0.0,
        separate=trivial_augment,
    )
    if trivial_augment:
        crop_and_flip, _, tensor_steps = train_transform
        train_transform = torchvision.transforms.Compose([
            crop_and_flip,
            torchvision.transforms.TrivialAugmentWide(),
            tensor_steps,
        ])
    size = setup.data_config["input_size"][-1]
    on_status(f"Transforms: train={train_transform.__class__.__name__}, image_size={size}")
    trained = plan.train.with_transform(_SampleTransform(train_transform, plan.image_column, plan.label_column))

    sampler = None
    if request.sampling_weights or request.exclude_zero_weight_training:
        try:
            from tlc.integration.torch.samplers import create_sampler

            sampler = create_sampler(
                plan.train,
                exclude_zero_weights=request.exclude_zero_weight_training,
                weighted=request.sampling_weights,
            )
        except Exception:
            logger.warning("Could not make a sampler of the sample weights", exc_info=True)
            on_status("The sample weights can't be used: training on every row, shuffled")
    train_loader: DataLoader[Any] = DataLoader(
        cast("Dataset[Any]", trained),
        batch_size=request.batch,
        shuffle=sampler is None,
        sampler=sampler,
        num_workers=request.workers,
        pin_memory=True,
        drop_last=True,
    )
    val_loader: DataLoader[Any] = DataLoader(
        cast("Dataset[Any]", setup.validated),
        batch_size=request.batch,
        shuffle=False,
        num_workers=request.workers,
        pin_memory=True,
    )
    on_status(f"Train: {plan.rows} samples, {len(train_loader)} batches")
    on_status(f"Val: {len(setup.validated)} samples, {len(val_loader)} batches")

    optimizer = _create_optimizer(model, request.optimizer, request.lr0, request.weight_decay)
    on_status(f"Optimizer: {request.optimizer}, lr={request.lr0}, weight_decay={request.weight_decay}")
    scheduler = _create_scheduler(optimizer, request.scheduler, epochs, request.warmup_epochs)
    on_status(f"Scheduler: {request.scheduler}, warmup={request.warmup_epochs}")

    criterion = nn.CrossEntropyLoss()
    mixup_fn = None
    if request.mixup_alpha > 0 or request.cutmix_alpha > 0:
        try:
            from timm.data.mixup import Mixup

            mixup_fn = Mixup(
                mixup_alpha=request.mixup_alpha, cutmix_alpha=request.cutmix_alpha, num_classes=plan.num_classes
            )
            criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
            on_status(f"Mixup: alpha={request.mixup_alpha}, CutMix: alpha={request.cutmix_alpha}")
        except Exception:
            logger.warning("Could not make MixUp and CutMix", exc_info=True)
            on_status("MixUp and CutMix can't be used: training without them")

    # Made also when collection is disabled: it keeps each epoch's metrics and the best model.
    run = _init_run(plan, run_name, root_url, "training", callbacks)

    # Periodic per-sample collection: a start epoch opts in, and collection then runs every interval epochs from
    # it, besides the pass after training on the best model. Without one only that pass collects.
    start = request.collection_epoch_start or 0
    interval = request.collection_epoch_interval
    periodic = start > 0

    def _collect_at(collect_model: nn.Module, epoch_tag: int, *, update_status: bool) -> None:
        """A per-sample metrics pass with ``collect_model``, each table's metrics tagged with ``epoch_tag``.

        ``update_status`` puts the run in its collecting state: for the pass after training, not for the passes
        while training, which leave it running.
        """
        if update_status:
            run.set_status_collecting()
        on_status(f"Collecting per-sample metrics (epoch {epoch_tag})...")
        _collect_metrics(
            model=collect_model,
            targets=_targets(plan, setup),
            run=run,
            device=device,
            plan=plan,
            epoch=epoch_tag,
            on_status=on_status,
            is_cancelled=is_cancelled,
        )

    best_val_acc = 0.0
    best_model_state = None
    best_epoch = 0
    last: dict[str, float] = {}

    on_status("Starting training...")

    for epoch in range(1, epochs + 1):
        if is_cancelled():
            on_status(f"Training cancelled at epoch {epoch}")
            break

        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0

        for batch_idx, (images, labels) in enumerate(train_loader):
            if is_cancelled():
                break

            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            if mixup_fn is not None:
                images, labels_mixed = mixup_fn(images, labels)
                outputs = model(images)
                loss = criterion(outputs, labels_mixed)
            else:
                outputs = model(images)
                loss = criterion(outputs, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * images.size(0)
            if mixup_fn is None:
                train_correct += (outputs.argmax(1) == labels).sum().item()
            train_total += images.size(0)

            if (batch_idx + 1) % max(1, len(train_loader) // 10) == 0 or batch_idx == len(train_loader) - 1:
                batch_frac = (batch_idx + 1) / len(train_loader)
                on_epoch(
                    epoch,
                    epochs,
                    {
                        "phase": "train",
                        "batch": batch_idx + 1,
                        "total_batches": len(train_loader),
                        "batch_frac": batch_frac,
                    },
                )

        if is_cancelled():
            break

        if scheduler is not None and not isinstance(scheduler, _PlateauAfterWarmup):
            scheduler.step()

        avg_train_loss = train_loss / max(train_total, 1)
        train_acc = 100.0 * train_correct / max(train_total, 1) if mixup_fn is None else 0.0

        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0

        with torch.no_grad():
            for batch_idx, (images, labels) in enumerate(val_loader):
                if is_cancelled():
                    break

                images = images.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)
                outputs = model(images)
                loss = criterion(outputs, labels)

                val_loss += loss.item() * images.size(0)
                val_correct += (outputs.argmax(1) == labels).sum().item()
                val_total += images.size(0)

                if (batch_idx + 1) % max(1, len(val_loader) // 5) == 0 or batch_idx == len(val_loader) - 1:
                    batch_frac = (batch_idx + 1) / len(val_loader)
                    on_epoch(
                        epoch,
                        epochs,
                        {
                            "phase": "val",
                            "batch": batch_idx + 1,
                            "total_batches": len(val_loader),
                            "batch_frac": batch_frac,
                        },
                    )

        if is_cancelled():
            break

        avg_val_loss = val_loss / max(val_total, 1)
        val_acc = 100.0 * val_correct / max(val_total, 1)
        if isinstance(scheduler, _PlateauAfterWarmup):
            scheduler.step(avg_val_loss)

        metrics: dict[str, Any] = {
            "train_loss": round(avg_train_loss, 4),
            "val_loss": round(avg_val_loss, 4),
            "val_acc": round(val_acc, 2),
        }
        if mixup_fn is None:
            metrics["train_acc"] = round(train_acc, 2)
        metrics["lr"] = round(optimizer.param_groups[0]["lr"], 6)
        last = {"train_loss": metrics["train_loss"], "val_loss": metrics["val_loss"]}

        on_epoch(epoch, epochs, metrics)
        on_status(f"Epoch {epoch}/{epochs}: val_acc={val_acc:.2f}%, val_loss={avg_val_loss:.4f}")

        try:
            tlc.log({"epoch": epoch, "val_accuracy": val_acc, "val_loss": avg_val_loss, "train_loss": avg_train_loss})
        except Exception:
            logger.warning("Could not log epoch %d's metrics to the run", epoch, exc_info=True)

        # The best epoch is the first with the highest validation accuracy, 0% included, so every run that
        # validates an epoch keeps a model.
        if best_model_state is None or val_acc > best_val_acc:
            best_val_acc = val_acc
            best_model_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            best_epoch = epoch

        # The last epoch is left to the pass after training, which collects the best model: collecting it here
        # too would write a second metrics table for the same model.
        if (
            not request.collection_disable
            and periodic
            and start <= epoch < epochs
            and (epoch - start) % interval == 0
            and not is_cancelled()
        ):
            try:
                _collect_at(model, epoch, update_status=False)
            except Exception:
                logger.exception("Collecting metrics after epoch %d failed", epoch)
                on_status(f"Collecting metrics after epoch {epoch} failed: training goes on")

    cancelled = is_cancelled()
    if cancelled:
        on_status(f"Training stopped at epoch {epoch}/{epochs}")
        try:
            run.set_status_cancelled()
        except Exception:
            logger.warning("Could not mark the stopped run cancelled", exc_info=True)
    else:
        if best_model_state is not None:
            model.load_state_dict(best_model_state)
            model = model.to(device)
            on_status(f"Restored best model from epoch {best_epoch} (val_acc={best_val_acc:.2f}%)")

        # The pass after training collects the best model, tagged with its epoch so that it lines up with the
        # periodic passes; it is left out when a periodic pass already collected that epoch.
        best_already_collected = periodic and start <= best_epoch < epochs and (best_epoch - start) % interval == 0
        if not request.collection_disable and not best_already_collected:
            try:
                _collect_at(model, best_epoch, update_status=True)
            except Exception:
                logger.exception("Collecting metrics after training failed")
                on_status("Collecting metrics failed: the run keeps each epoch's metrics and the best model")

        try:
            run.set_status_completed()
            on_status(f"Run completed: {run.url}")
        except Exception:
            logger.warning("Could not mark the run completed", exc_info=True)
            on_status("The run can't be marked completed: see the Compute Service's log")

    if best_model_state is not None and not cancelled and request.copy_model_to_run:
        from tlc_plugin_sdk.shared.model_storage import save_model_to_run, store_model_info_in_run

        try:
            model_path = save_model_to_run(
                run_url=str(run.url),
                model_data=best_model_state,
                filename="best_model.pt",
                on_status=on_status,
            )
            store_model_info_in_run(
                run=run,
                model_name=request.model_name,
                model_path=model_path,
                source_url=normalize_url(request.pretrained_model_url),
                on_status=on_status,
            )
        except Exception:
            logger.exception("Could not save the best model to the run")
            on_status("The best model can't be saved to the run: see the Compute Service's log")

    del model, train_loader, val_loader
    if best_model_state is not None:
        del best_model_state
    torch.cuda.empty_cache()
    gc.collect()

    if not best_epoch:
        return Outcome(run)
    return Outcome(run, {"best_val_acc": round(best_val_acc, 2), "best_epoch": best_epoch, **last})


def _without_mismatched_classifier(
    model: nn.Module, state: dict[str, Any], on_status: Callable[[str], None]
) -> dict[str, Any]:
    """The checkpoint's weights without its classifier's when their shapes differ from the model's.

    A checkpoint trained on another number of classes then fine-tunes with a new classifier. Any other weight
    whose shape differs still fails the load.
    """
    classifier = model.pretrained_cfg.get("classifier") or ()
    prefixes = (classifier,) if isinstance(classifier, str) else tuple(classifier)
    shapes = {key: value.shape for key, value in model.state_dict().items()}
    dropped = [
        key
        for key, value in state.items()
        if key in shapes
        and getattr(value, "shape", shapes[key]) != shapes[key]
        and any(key.startswith(f"{prefix}.") for prefix in prefixes)
    ]
    if not dropped:
        return state
    on_status(f"The checkpoint's classifier has another class count: training a new one ({', '.join(dropped)})")
    return {key: value for key, value in state.items() if key not in dropped}


def collect(plan: Plan, run_name: str, root_url: str, callbacks: dict[str, Any]) -> Outcome:
    """Collect per-sample metrics with the plan's model on its tables, without training, into a new run.

    Args:
        plan: Which model, on which tables, into which project.
        run_name: The run's name; empty leaves it to tlc.
        root_url: The project root the run goes under; empty leaves it to tlc.
        callbacks: ``on_run`` (the run, once made), ``on_status`` (a line of what it does) and ``is_cancelled``.

    Returns:
        The run.

    """
    from tlc_plugin_timm.plan import Outcome

    on_status = callbacks.get("on_status", lambda m: None)
    is_cancelled = callbacks.get("is_cancelled", lambda: False)

    setup = _setup(plan, on_status, training=False)
    setup.model.eval()
    run = _init_run(plan, run_name, root_url, "collection", callbacks)

    run.set_status_collecting()
    on_status("Collecting per-sample metrics...")
    _collect_metrics(
        model=setup.model,
        targets=_targets(plan, setup),
        run=run,
        device=setup.device,
        plan=plan,
        on_status=on_status,
        is_cancelled=is_cancelled,
    )

    if is_cancelled():
        run.set_status_cancelled()
        on_status(f"Collection cancelled: {run.url}")
    else:
        run.set_status_completed()
        on_status(f"Collection completed: {run.url}")

    del setup
    torch.cuda.empty_cache()
    gc.collect()
    return Outcome(run)


def _targets(plan: Plan, setup: _Setup) -> list[tuple[str, Any, Any]]:
    """The tables metrics are collected on, each as its split's name, its view and the table itself.

    The training table unless Val Only asks for the validation table alone; the validation table when there is one.
    """
    targets = []
    if not plan.request.collection_val_only or plan.val is None:
        targets.append(("train", setup.evaluated, plan.train))
    if plan.val is not None:
        targets.append(("val", setup.validated, plan.val))
    return targets


def _collect_metrics(
    *,
    model: nn.Module,
    targets: list[tuple[str, Any, Any]],
    run: Any,
    device: torch.device,
    plan: Plan,
    on_status: Any,
    is_cancelled: Any,
    epoch: int | None = None,
) -> None:
    """Extract embeddings and per-sample metrics, reduce, and store via run.add_metrics().

    Args:
        model: Trained or pretrained timm model.
        targets: The tables to collect on, as :func:`_targets` gives them.
        run: 3LC Run object.
        device: Torch device.
        plan: The batch size, the loader processes, the embeddings and the loss to collect, the label column whose
            schema the predicted column copies, and the classes.
        on_status: Status callback.
        is_cancelled: Cancellation check callback.
        epoch: When set, tag the written metrics table with this epoch (added
            as a constant column) so collections from different epochs stay
            distinguishable.

    """
    import tlc

    request = plan.request
    embeddings_dim = request.image_embeddings_dim
    embeddings_reducer = request.image_embeddings_reducer
    num_classes = plan.num_classes
    model.eval()

    # Check if model supports forward_features + forward_head (all timm models do)
    use_forward_head = hasattr(model, "forward_features") and hasattr(model, "forward_head")

    criterion = nn.CrossEntropyLoss(reduction="none") if request.collect_loss and num_classes > 0 else None

    # ── Pass 1: Inference — collect raw embeddings + predictions per split ──
    split_results: list[dict[str, Any]] = []
    for split_name, view, table in targets:
        if is_cancelled():
            break

        on_status(f"Collecting metrics on {split_name} ({len(view)} samples)...")

        loader = DataLoader(
            view,
            batch_size=request.batch,
            shuffle=False,
            num_workers=request.workers,
            pin_memory=True,
        )

        all_embeddings: list[np.ndarray] = []
        all_predicted: list[np.ndarray] = []
        all_confidence: list[np.ndarray] = []
        all_loss: list[np.ndarray] = []

        with torch.no_grad():
            for images, labels in loader:
                if is_cancelled():
                    break

                images = images.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)

                # Extract embeddings and logits using timm's forward_features/forward_head
                if use_forward_head:
                    # timm models expose forward_features/forward_head dynamically;
                    # nn.Module's typed __getattr__ surfaces them as Tensor, so bind
                    # through a Callable cast to call them.
                    forward_features = cast("Callable[..., torch.Tensor]", model.forward_features)
                    forward_head = cast("Callable[..., torch.Tensor]", model.forward_head)
                    features = forward_features(images)
                    embeddings_batch = forward_head(features, pre_logits=True)
                    outputs = forward_head(features)
                    all_embeddings.append(embeddings_batch.cpu().numpy())
                else:
                    outputs = model(images)

                # Classification metrics
                if num_classes > 0 and outputs.dim() == 2 and outputs.size(1) > 1:
                    probs = F.softmax(outputs, dim=1)
                    predicted = outputs.argmax(dim=1)
                    confidence = torch.gather(probs, 1, predicted.unsqueeze(1)).squeeze(1)
                    all_predicted.append(predicted.cpu().numpy())
                    all_confidence.append(confidence.cpu().numpy())

                    if criterion is not None:
                        loss_per_sample = criterion(outputs, labels)
                        all_loss.append(loss_per_sample.cpu().numpy())

        if is_cancelled():
            break

        split_results.append({
            "split_name": split_name,
            "table": table,
            "embeddings": np.vstack(all_embeddings) if all_embeddings else None,
            "predicted": np.concatenate(all_predicted) if all_predicted else None,
            "confidence": np.concatenate(all_confidence) if all_confidence else None,
            "loss": np.concatenate(all_loss) if all_loss else None,
        })

    # ── Pass 2: Reduce embeddings — fit on train, transform all splits ──
    # This ensures train and val embeddings share the same coordinate space.
    if embeddings_dim > 0 and not is_cancelled():
        train_emb = next(
            (s["embeddings"] for s in split_results if s["split_name"] == "train" and s["embeddings"] is not None), None
        )
        if train_emb is not None:
            on_status(f"Fitting {embeddings_reducer} on train embeddings: {train_emb.shape} → {embeddings_dim}D")
            reducer = _fit_reducer(train_emb, embeddings_dim, embeddings_reducer)
            if reducer is not None:
                for sr in split_results:
                    if sr["embeddings"] is not None:
                        on_status(f"Transforming {sr['split_name']} embeddings ({sr['embeddings'].shape[0]} samples)")
                        sr["reduced"] = _transform_embeddings(reducer, sr["embeddings"])
        else:
            # No train embeddings (val-only mode) — fit on whatever we have
            for sr in split_results:
                if sr["embeddings"] is not None:
                    on_status(
                        f"Reducing {sr['split_name']} embeddings: {sr['embeddings'].shape} → "
                        f"{embeddings_dim}D ({embeddings_reducer})"
                    )
                    sr["reduced"] = _reduce_embeddings(sr["embeddings"], embeddings_dim, embeddings_reducer)

    # ── Pass 3: Store metrics per split ──
    for sr in split_results:
        if is_cancelled():
            break

        split_name = sr["split_name"]
        table = sr["table"]
        run_metrics: dict[str, Any] = {}
        column_schemas: dict[str, Any] = {}

        reduced = sr.get("reduced")
        if reduced is not None:
            run_metrics["embeddings"] = list(reduced)
            # Declare the reduced embedding as a fixed-size vector (e.g. 2D → min=max=2),
            # otherwise add_metrics infers a variable-sized list and the frontend can't
            # treat it as plottable coordinates.
            column_schemas["embeddings"] = tlc.schemas.Float32Schema(
                shape=(embeddings_dim,),
                display_name=f"Embedding ({embeddings_dim}D)",
            )
            on_status(f"Reduced {split_name} embeddings: {reduced.shape}")

        if request.image_embeddings_keep_full and sr["embeddings"] is not None:
            run_metrics["full_embeddings"] = list(sr["embeddings"])
            on_status(f"Full {split_name} embeddings: {sr['embeddings'].shape}")

        if sr["predicted"] is not None:
            run_metrics["predicted"] = sr["predicted"]
            # The predicted column takes the label column's schema, and so its classes' names.
            try:
                label_schema = table.rows_schema.values.get(plan.label_column)
                if label_schema is not None:
                    column_schemas["predicted"] = copy.deepcopy(label_schema)
            except Exception:
                logger.warning("Could not copy the schema of %s's labels", split_name, exc_info=True)

        if sr["confidence"] is not None:
            run_metrics["confidence"] = sr["confidence"]

        if sr["loss"] is not None:
            run_metrics["loss"] = sr["loss"]

        if run_metrics:
            on_status(f"Storing {split_name} metrics ({len(run_metrics)} columns)...")
            try:
                run.add_metrics(
                    run_metrics,
                    foreign_table_url=str(table.url),
                    schema=column_schemas or None,
                    constants={"epoch": epoch} if epoch is not None else None,
                )
            except Exception:
                logger.exception("Could not store the %s metrics", split_name)
                on_status(f"The {split_name} metrics can't be stored: see the Compute Service's log")

    del split_results
    gc.collect()


def _fit_reducer(embeddings: np.ndarray, target_dim: int, reducer_name: str) -> Any:
    """Fit a dimensionality reducer on embeddings (typically train set).

    Returns the fitted reducer object, or None on failure.
    """
    n = len(embeddings)
    if n < 3:
        return None

    n_neighbors = min(15, max(2, n - 1))

    try:
        if reducer_name == "pacmap":
            import pacmap

            reducer = pacmap.PaCMAP(n_components=target_dim, n_neighbors=n_neighbors)
            reducer.fit(embeddings)
            return reducer
        else:
            import umap

            reducer = umap.UMAP(n_components=target_dim, n_neighbors=n_neighbors, min_dist=0.1, random_state=42)
            reducer.fit(embeddings)
            return reducer
    except Exception as e:
        logger.warning("Fitting reducer failed: %s", e)
        return None


def _transform_embeddings(reducer: Any, embeddings: np.ndarray) -> np.ndarray | None:
    """Transform embeddings using an already-fitted reducer."""
    try:
        transformed: np.ndarray = reducer.transform(embeddings)
        return transformed
    except Exception as e:
        logger.warning("Embedding transform failed: %s", e)
        return None


def _reduce_embeddings(embeddings: np.ndarray, target_dim: int, reducer_name: str) -> np.ndarray | None:
    """Reduce high-dimensional embeddings using UMAP or PaCMAP (fit+transform in one step).

    Used as fallback when there's no separate train set to fit on.
    """
    n = len(embeddings)
    if n < 3:
        return None

    n_neighbors = min(15, max(2, n - 1))

    try:
        if reducer_name == "pacmap":
            import pacmap

            reducer = pacmap.PaCMAP(n_components=target_dim, n_neighbors=n_neighbors)
            pacmap_reduced: np.ndarray = reducer.fit_transform(embeddings)
            return pacmap_reduced
        else:
            import umap

            reducer = umap.UMAP(n_components=target_dim, n_neighbors=n_neighbors, min_dist=0.1, random_state=42)
            umap_reduced: np.ndarray = reducer.fit_transform(embeddings)
            return umap_reduced
    except Exception as e:
        logger.warning("Embedding reduction failed: %s", e)
        return None


def _create_optimizer(model: nn.Module, name: str, lr: float, weight_decay: float) -> torch.optim.Optimizer:
    """Create an optimizer by name."""
    name = name.lower()
    params = model.parameters()
    if name == "sgd":
        return torch.optim.SGD(params, lr=lr, momentum=0.9, weight_decay=weight_decay)
    elif name == "adam":
        return torch.optim.Adam(params, lr=lr, weight_decay=weight_decay)
    elif name == "lamb":
        try:
            from timm.optim import Lamb

            optimizer: torch.optim.Optimizer = Lamb(params, lr=lr, weight_decay=weight_decay)
            return optimizer
        except ImportError:
            return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    else:  # adamw (default)
        return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)


class _PlateauAfterWarmup:
    """The linear warmup, then ReduceLROnPlateau on the validation loss; stepped with each epoch's loss."""

    def __init__(self, optimizer: torch.optim.Optimizer, warmup_epochs: int) -> None:
        self._warmup_epochs = max(0, warmup_epochs)
        self._warmup = (
            torch.optim.lr_scheduler.LinearLR(
                optimizer, start_factor=WARMUP_START_FACTOR, end_factor=1.0, total_iters=self._warmup_epochs
            )
            if self._warmup_epochs
            else None
        )
        self._plateau = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=PLATEAU_FACTOR, patience=PLATEAU_PATIENCE
        )
        self._epochs = 0

    def step(self, val_loss: float) -> None:
        self._epochs += 1
        if self._warmup is not None and self._epochs <= self._warmup_epochs:
            self._warmup.step()
        else:
            self._plateau.step(val_loss)


def _create_scheduler(
    optimizer: torch.optim.Optimizer,
    name: str,
    epochs: int,
    warmup_epochs: int,
) -> Any:
    """Create a learning rate scheduler with optional linear warmup.

    Args:
        optimizer: The optimizer to schedule.
        name: Scheduler name — "cosine", "step", or "plateau".
        epochs: Total training epochs.
        warmup_epochs: Number of warmup epochs (linear ramp from ~0 to base LR).

    Returns:
        A scheduler stepped once per epoch: "plateau"'s with the epoch's validation loss.

    """
    name = name.lower()

    if name == "plateau":
        return _PlateauAfterWarmup(optimizer, warmup_epochs)

    # Build the main scheduler over the post-warmup epochs
    main_epochs = max(1, epochs - warmup_epochs)
    if name == "step":
        main_scheduler: torch.optim.lr_scheduler.LRScheduler = torch.optim.lr_scheduler.StepLR(
            optimizer, step_size=max(1, main_epochs // 3), gamma=0.1
        )
    else:  # cosine (default)
        main_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=main_epochs)

    # If no warmup requested, just return the main scheduler
    if warmup_epochs <= 0:
        return main_scheduler

    warmup_scheduler = torch.optim.lr_scheduler.LinearLR(
        optimizer, start_factor=WARMUP_START_FACTOR, end_factor=1.0, total_iters=warmup_epochs
    )

    return torch.optim.lr_scheduler.SequentialLR(
        optimizer, schedulers=[warmup_scheduler, main_scheduler], milestones=[warmup_epochs]
    )
