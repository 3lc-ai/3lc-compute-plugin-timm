# 3lc-compute-plugin-timm

The **timm training** plugin for the [3LC compute service](https://github.com/3lc-ai) — fine-tune
any of 1,000+ pretrained image classifiers from [timm](https://github.com/huggingface/pytorch-image-models)
(PyTorch Image Models) on your data, with per-sample metrics, embedding collection, and live
SocketIO progress.

A standalone, venv-isolated plugin distribution, licensed **Apache-2.0**.

## How it's consumed

The host never installs this distribution into its own venv. It is delivered through any of the
three plugin Sources, all converging on the same out-of-process worker in a managed venv:

- **Folder Source (dev):** point the service at this repo's `src/`
  (`--plugin-dir ../3lc-compute-plugin-timm/src` or `TLC_COMPUTE_EXTERNAL_PLUGIN_DIRS`). Provisioning runs
  `uv sync --extra timm` against this repo.
- **Index:** `3lc-compute-plugin-timm[timm]==<ver>`.
- **GitHub:** `github:3lc-ai/3lc-compute-plugin-timm@v<ver>`.

The heavy stack (`timm`, `torch`, `torchvision`, `pacmap`, `umap-learn`) lives behind the **`[timm]`
extra** named by `runtime.provision_extra` in `src/tlc_plugin_timm/plugin.toml` and is installed
**only** into the plugin's provisioned venv — never the host venv. The base dependencies are the
SDK and core floors only.

## Dev setup

```bash
uv sync --extra timm     # exactly what the host provisions into the plugin's venv
uvx --from 'ruff>=0.15,<0.16' ruff check .
```

To develop against a sibling `3lc-plugin-sdk` checkout, override its source **uncommitted**:

```toml
# pyproject.toml [tool.uv.sources]  (local dev only — do not commit)
3lc-plugin-sdk = { path = "../3lc-plugin-sdk", editable = true }
```

The plugin contract and author guide live in
[`3lc-plugin-sdk`](https://3lc-ai.github.io/3lc-plugin-sdk/).

## Staged SDK and publishing

The staged `3lc` core and SDK 0.7 are not on PyPI yet; `pyproject.toml` routes both to the private
staging index. Set the index credentials in your shell before `uv sync --locked --group dev`
(keep tokens out of source files); nothing else is needed:

```bash
export UV_INDEX_STAGING_USERNAME="<staging index username>"
export UV_INDEX_STAGING_PASSWORD="<staging index token>"
```

Run the Release workflow manually for a verified build artifact. Set `publish=true` to
upload it to the private staging index; publishing is disabled by default. Staged builds are
pre-releases numbered `X.Y.Z.devN`, where `X.Y.Z` is the version in `pyproject.toml` and `N` is the
workflow's run number times 100 plus the run attempt, for example `0.2.7.dev4201`; the distribution
and every plugin manifest get the same version. They sort below the `X.Y.Z` release and above earlier
`X.Y.Z.devN` builds, and a re-run gets a version of its own. Being pre-releases, they satisfy a
requirement only when it names a pre-release or the resolver allows pre-releases, so a consumer
usually pins the exact build (`==0.2.7.dev4201`).

In source the plugin requires the lines it builds against (`3lc>=3.5.0.dev0`,
`3lc-compute-plugin-sdk>=0.7.0.dev0`). Public PyPI publishing is a separate `v*` tag flow: the
release job writes the release floors (`>=3.5.0`, `>=0.7.0`) with `scripts/release_floors.py` and
refuses to publish until those versions are released on PyPI, so release 3lc and the SDK first and
push the plugin tag only once their PyPI uploads have finished. Right after an upload PyPI can still
answer 404 from its cache; rerun the job then. Before tagging, drop the staging sources for 3lc and
the SDK from `[tool.uv.sources]` and relock, so the release is tested with the released versions; the
release job refuses a `uv.lock` that takes either from another index. After the tag, raise `version`
in `pyproject.toml` and the plugin manifest on `main`: a staged run refuses a version that is already
tagged, since its `X.Y.Z.devN` would sort below the release. The steps are listed at the top of
`.github/workflows/release.yml`.
