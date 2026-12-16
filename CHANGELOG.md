# Changelog

All notable changes to `3lc-compute-plugin-timm` are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

- Derive the output project when the primary table changes; keep same-project settings, reset defaults across projects with Undo, and preserve explicit saved presets.


### Added

- **The Assistant can train and collect with timm.** The plugin offers the tool `train_timm`, made from the
  request a job runs with: the tables, the model, the mode and each training setting with its range and
  choices. Its answer names the run as soon as it exists, and once training ends its best validation
  accuracy and last losses.

### Changed

- Accepts plugin SDK 0.6 (`3lc-compute-plugin-sdk<0.7.0`), so the plugin's workers get SDK 0.6's
  worker: a job's outcome survives a controller that disconnects or restarts mid-run.
#### Table fields

- **Train Table URL and Validation Table URL are the Hub's table field (`<tlc-table-field>`).** Browse…, or a
  double-click in the empty field, opens Browse Tables, which opens at the field's table and tags the table the
  other field holds. The fields keep their ids, so presets, the swap button and `oninput=` work as before. The
  plugin needs Hub 1.2.0 (`min_frontend_version`).
- **The Browse panel under Pretrained Model URL is the SDK's file chooser:** a Location line, a path bar
  that follows the browsing, a click that opens a folder or picks the file, the keyboard; and a
  double-click in the empty field opens it.

#### Presets

- **The Config bar is the SDK's preset bar.** One line at the top of the form: a select with Default
  settings and the saved presets (model, task and age in the label), Save as… that opens a prefilled
  name field in the bar, and a trash icon that asks in the bar. The entry the form came from gains
  "· modified" once the form differs; picking it again reverts. A preset is a template of the whole
  form, tables included: picking one fills the form, only Save writes one, and **the form no longer
  saves itself**: neither Train nor an edit writes into the selected config, so a setup kept as a
  reference stays as it was. The "Config Name" field and "+ New", "Save New" and "Delete" are gone
  with the bar. Saved configs appear as presets as they are; the config the old bar remembered opens
  once more, then the page opens as it was last left in this browser.
- **Opened from a table**, the table replaces the preset's tables (a validation table it does not
  cover is cleared) and stays while the page is open, also when another preset is picked.
- A preset's image size now survives picking it: the model's info used to overwrite it.
- The run body's `project_config` carries the preset's `id` and `name` only while the form is
  unchanged from it, so the job card can name it. Requires SDK 0.5.5.

#### Actions that cannot run yet

- **Start waits until a run can start, and says why.** It stays disabled until there is a train
  table with an image column, the table has been read, and a model is named; the line under it and
  its tooltip name the first thing missing ("Choose a train table to enable Start timm Training.",
  "Wait while the train table is read to enable …", "Choose another train table to enable …: this one
  could not be read.", "Choose a model to enable …"), with the label the button shows in Collect mode
  ("Start Collection"). Any model name is accepted, listed or not: an untagged name like `resnet50`, a
  preset's, or an architecture fine-tuned from a Pretrained Model URL. This replaces the "Please
  select…" alerts. A press sends one run request: Start stays disabled until it answers.
- **Swap ⇅ is disabled while both table fields are empty**, and says so in its tooltip.
- **The Train Table URL and Model are marked required** in the Hub's style: a red * on the label, and a
  red wash while the field is empty.
- The Train mode's tooltip on a table without labels reads "Choose a train table with a label column
  to enable Train."
- `/detect-task` answers a table that cannot be read with an `error` as well as its `details`.

#### Data movement

- **The manifest declares the data a run reads.** `[runtime] data_inputs` names the train and val
  table URLs and the pretrained checkpoint in the run body, so a Hub that plans data movement asks
  where that data is for the chosen machine (this computer or a GPU node) before the run starts.
- **The "Read this data from somewhere else for this run" card.** It checked only the host's disk
  and saved an alias override with the config, which then applied to every later run of that config.
  The Hub's run dialog now asks where a table's data is when the target cannot find it, and the SDK
  worker applies the answer around the job. An override saved with an older config is ignored.


#### Starting a job

- **A start is checked before it is queued**, and one the job can't run is refused with a sentence per
  field, which the page shows after "Not started:", with Start ready again. Refused: a value outside the
  range or choices its field offers (Batch above 512, a Learning Rate of 0, which the job used to take as
  typed); a table that can't be opened, or its latest revision with Use Latest (training went on with the
  revision given); a table without an image column; Train on a table without labels, or with labels that
  aren't class numbers; a validation table without the training table's image and label columns; a model
  timm doesn't know, or weights timm has no such tag for (a `hf-hub:` or `local-dir:` model passes); an
  Image Size other than the one a fixed-size model takes; fewer rows to train on than one Batch; a Project
  other than the one the job was started for.
- **A start carries the form.** 0.2.0 to 0.2.4's pages sent only the selected preset's id, and the job
  read the preset from the worker's store; such a start is refused. A job queued by one of them before
  the update fails: start it again from the page.
- **An empty Image Size is the model's own input size.** The job failed on an empty one.
- **The job's card says what it runs.** Its title names the preset, the run, the model and Collect; a
  metric card follows each loss, accuracy and learning rate an epoch reports; and when it ends, it says
  what it trained or collected, with the best validation accuracy and its epoch. The run records the request it ran as `3LC/form`, with the
  tables' resolved revisions.
- **A training job whose run can't be made fails before training**, where it trained on with no run to
  keep the model or the metrics in.
- **A job that fails says what to do**: "Training ran out of memory: lower Batch or Image Size", or to
  try again and see the Compute Service's log, where the trace is. It said the error's own text.
- **The job's fields have the names the YOLO plugin uses**: `workers`, `batch`, `imgsz`, `lr0`, `erasing`,
  `collection_epoch_interval`, `image_embeddings_keep_full`, `project` and `run`. The page and saved
  presets keep their names; a job reads both.

#### Other changes
- Lock the staged 3lc 3.5.0.dev149866 and SDK 0.5.0.20261007121635.34.1; require the staged core
  directly (`3lc>=3.5.0.dev149866,<4.0.0`, also the floor of the `3lc[pacmap,umap]` extra) and resolve
  it from the `staging` index.
- CI runs on pull requests into, and pushes to, `config-service-poc` as well as `main`.
- Require plugin SDK `>=0.5.0,<0.6.0` and lock the private POC build.
- Resolve the plugin SDK from the explicit `staging` index declared in `pyproject.toml`; developers and CI
  need only `UV_INDEX_STAGING_USERNAME` / `UV_INDEX_STAGING_PASSWORD`.
- Stamp and validate package and manifest versions together before publication.
- Manual builds publish only to private CloudRepo when explicitly requested.
- Runs are created under the project root the job carries (`ctx.project_root_url`), not the worker's
  configured root.

### Fixed

- **The Validation Table's help says what an empty field does.** It said a split of the train table was
  used; training validates on the whole training table, and the help now says so.
- **The model picker fills once timm can list its models.** A listing that failed once (timm not yet
  installed in the plugin's environment, or its cache unreadable) was kept as an empty list, so the
  picker stayed empty until the plugin restarted. A failed listing is now asked again.
- **A model name typed in the picker gets its info as a picked one does.** Only a model clicked in the
  list showed its size, parameters and embedding width and set Image Size; a name typed by hand kept the
  previous model's info line and Image Size. As the field is left, a typed name now shows its own info
  and sets Image Size from it, or shows timm's error for a name it doesn't know.
- **A training run that never validates above 0% keeps a model.** The best epoch had to beat 0%, so such
  a run restored nothing, tagged the collection after training as epoch 0 and saved no model to the run.
  The best epoch is now the first with the highest validation accuracy, 0% included.
- **Training fine-tunes a checkpoint made for another number of classes.** A Pretrained Model URL whose
  classifier had another class count than the table failed the load with a size mismatch. Training now
  keeps the rest of the checkpoint and starts a new classifier, and says so in the job's log. Collection
  still needs a checkpoint for the table's classes.
- **Auto Augment "TrivialAugment" trains.** Every training job with it failed at setup with "Unknown AA
  policy trivialaugment": timm has no such policy. The job now augments with torchvision's
  TrivialAugment, in the place timm gives its own policies.
- **Scheduler "Plateau" schedules the learning rate.** It trained at the full rate throughout, without
  its warmup. It now warms up like the other schedules, then cuts the rate tenfold once the validation
  loss has not fallen for 10 epochs.
- **Disable Collection keeps the run and the model.** With Disable Collection on, training made no run,
  so the best model was saved nowhere and the job reported no run. It now makes and completes the run,
  with each epoch's metrics and the best model; only the per-sample collection is left out.
- **A training job's progress moves within each epoch.** The job card's bar stood at the start of an
  epoch until the next one began; it now follows the training batches, and while the epoch's
  validation runs its label ends in "Validating".
- **A training run is marked completed when a periodic collection already collected its best epoch.**
  With a Collection Start Epoch set, a run whose best epoch was collected during training skipped the
  collection after training, and with it the step that completes the run: the run stayed "running".
- **A preset's id names a file in the preset store and nowhere else.** Saving a preset under an id with
  `/` or `..` wrote its file outside the store, and a job given such an id read its settings from
  there, or stamped its last run by saving what of the file fitted as a timm preset. The save is
  refused (400), and so is a start with such an id.
- **A run no longer sends the previous table's task and columns.** When the train table changed, the
  task and the image and label columns detected for the table before stayed in the form until
  detection answered, and for good when it failed, so a run started meanwhile read the new table by
  the old table's column names. They are now cleared as soon as the table changes, Start waits for the
  answer, and an answer for a table no longer in the field is ignored.

## [0.2.6] - 2026-09-11

### Fixed
- `plugin.toml` version now matches the package version. 0.2.5's release commit bumped
  `pyproject.toml` but not the manifest, which failed the release workflow's version-parity
  gate before publish — 0.2.5 never reached PyPI.

## [0.2.5] - 2026-09-10

### Added
- The run body carries the frozen training config inline (`project_config`) and `run_job`
  prefers it over the `config_id` store lookup, so a job is self-contained: a worker whose
  store does not hold the config (a fresh machine) can still run it. The store lookup remains
  the fallback for older fragments and direct API calls.
- The sidebar icon carries the Hugging Face mark, where timm lives.

### Changed
- Requires plugin SDK `>=0.4.0,<0.5.0` (was `>=0.3.1,<0.4.0`).

### Fixed
- Recording `last_run` on the saved config after a finished run is best-effort: it no longer
  fails a completed job when the store has no such config.

## [0.2.4] - 2026-09-07

### Changed
- Requires `3lc>=3.3.0` (was `>=3.0.0`), so the plugin venv resolves the current 3lc release.

## [0.2.3] - 2026-08-31

### Changed
- Training jobs are launched through the SDK's `PluginJobs.start` instead of a hand-rolled
  `POST /run`. A job started from a project page with the 3LC Project field left blank is now
  stamped with that project and appears in its Queue & Progress panel (an explicit project
  still wins). When the host answers that the plugin environment is still being built (or its
  build failed), the log says so instead of tracking an undefined job id.

## [0.2.2] - 2026-08-27

### Changed
- Requires plugin SDK `3lc-compute-plugin-sdk>=0.3.1,<0.4.0`, pinned without the `[shared]`
  extra: since SDK 0.3.1 the `3lc` data plane is a base dependency of the SDK, and the extra is a
  deprecated no-op.
- Job outcome is reported through the generic job channel: the run URL via `ctx.result`, so
  the Queue & Progress card's **Open** link works for timm jobs; failures propagate as the
  job's `error` (validation failures such as a missing config carry a clean, user-facing
  message). The plugin-private `job_completed` / `job_failed` events are gone; the fragment
  tracks completion and failure on the host's `job_update` channel instead. The rich
  `job_status` / `epoch_progress` events are unchanged.
- The plugin page is a launcher and the Queue is the durable view: on (re)mount the fragment
  asks the host for queued/running timm jobs and shows a compact running-state banner with
  live progress and an Open link, instead of an empty form over a job that is still running.
- The fragment's Open link points at the run detail page when the job reported a run URL,
  falling back to the project page.

## [0.2.1] - 2026-08-21

### Changed
- Packaging: added a PyPI project README (`README-wheel.md`) and tightened the distribution
  description. No functional or contract change.

## [0.2.0] - 2026-08-19

### Added
- The pretrained-checkpoint field uses the SDK's shared data-source picker: browse the compute
  node's filesystem (confined to operator-configured roots) instead of typing a path blind.
  The SDK's `/browse` route is mounted alongside the plugin's own routes (#5).

### Changed
- **Distribution moved to PyPI**: tagged releases publish `3lc-compute-plugin-timm` to public
  PyPI via Trusted Publishing; the CloudRepo index (pypi.3lc.ai) is no longer needed to install
  the plugin. Manual prerelease builds keep publishing to CloudRepo for a grace period (#5).
- The plugin SDK pin is `>=0.2.2,<0.3.0`, resolved from public PyPI (the SDK's home since
  0.2.2) — no custom indexes remain besides the CUDA torch index (#5). Earlier steps on the
  way: the pin was widened to `>=0.2.0,<0.3.0` (#2), and `3lc` moved to public PyPI with the
  3.2 rust release (#3).

### Fixed
- Training jobs are attributed to the configured 3LC project in the generic Queue &
  Progress panel: the run request now carries `project_name`, which the host reads from
  the request body only — the value stored in the saved config never reached the job
  record, so jobs were hidden from every project-filtered view (#4).
- A `~`-prefixed pretrained-checkpoint path is expanded at ingress instead of reaching
  `torch.load` literally and failing mid-job with an opaque file-not-found (#5).

## [0.1.3] - 2026-07-03

### Fixed
- The plugin manifest version and the distribution version are bumped together, so the version
  the plugin card reports matches the installed distribution.

## [0.1.2] - 2026-07-03

### Fixed
- The CUDA torch index is applied on Windows as well as Linux, so GPU-enabled installs work on
  Windows hosts.

### Changed
- The plugin SDK dependency is resolved from the public package index under its final name
  `3lc-compute-plugin-sdk` (was a git pin).

## [0.1.1] - 2026-07-01

### Added
- PaCMAP and UMAP dimensionality-reduction dependencies (via the `3lc[pacmap,umap]` extras) so
  embedding visualizations work out of the box.

## [0.1.0] - 2026-07-01

First release, extracted from the `3lc-compute-plugins` umbrella into its own repository.

### Added
- The timm training plugin for the 3LC compute service: fine-tune any of the 1000+ PyTorch Image
  Models on 3LC tables, with per-sample metrics and embeddings collected to 3LC runs. GPU-classed
  and venv-isolated; distributed as `3lc-compute-plugin-timm`.
