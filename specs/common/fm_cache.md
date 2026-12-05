# FM Cache

Related: **Read first** [fm_runtime](fm_runtime.md). **See also** [fm_provider](fm_provider.md), [fm_utils](fm_utils.md), [common cli](cli.md).

## Overview

The FM cache owns every byte cvsuite writes to disk on behalf of a foundation model: provider virtual environments, git checkouts, model repositories, per-run staging, and the `cvsuite common` commands that inspect and purge them. It is more than a weights folder: local providers depend on it for their Python runtimes and working directories, so the setup-script contract is part of this spec.

Two properties shape it. The cache lives outside the installed package, because an installed `site-packages` may be read-only, is wiped on upgrade, and is invisible to the user. And Hugging Face weights are shared with the user's own Hugging Face cache by symlink, so a checkpoint already downloaded for another project is not downloaded twice. Everything sits under one root so the user can see which models exist. See [the central cache note](../logs/2026-09-20_central-model-cache.md).

## Language

- **Cache root** (`CVSUITE_HOME`): the single directory holding everything below.
- **Models dir**: `models/<org>/<name>/` under the root, one folder of plain files per Hugging Face model repo.
- **Hub**: a cache in the standard Hugging Face layout under the root, filled only by what third-party libraries fetch on their own.
- **Owned vs shared model**: a model folder cvsuite downloaded, or a symlink to a snapshot in the user's own Hugging Face cache.
- **Model marker**: `.cvsuite.json`, written into an owned folder after a download finishes. It holds `revision` (the commit), `requested` (the revision asked for) and `full` (the whole repo was fetched).
- **Partial model**: an owned folder without a marker, left by an interrupted download.
- **Stage dir**: throwaway per-provider directory for dynamic modules and offload files.
- **Part**: one subtree selectable for purge: `venv`, `weights`, `pkgs`, or the shared `models`.

## Map

- `common/fm/core/paths.py`: root resolution, model folder layout, completeness checks and markers. Imports nothing heavy.
- `common/fm/core/utils.py`: model resolution and download.
- `common/cache/core.py`: listing and purge logic.
- `common/cache/commands/`: the `cvsuite common` commands ([common cli](cli.md)).
- `common/fm/providers/setup_venv/<provider>.sh`: per-provider environment setup.

## Contracts

### Layout

```
$CVSUITE_HOME
├── models/<org>/<name>/                    # owned: real files plus .cvsuite.json
├── models/facebook/sam3 -> ~/.cache/huggingface/hub/models--facebook--sam3/snapshots/<sha>
├── hub/                                    # HF layout, for what libraries fetch on their own
└── providers/<provider>/
    ├── venv/                               # managed runtime
    ├── weights/                            # non-HF artifacts, torch hub, script tmp and pip cache
    ├── pkgs/                               # upstream git checkouts (sam3, dim_edit)
    ├── stage/                              # dynamic modules and offload, cleared every run
    └── import_root/cvsuite -> <package>     # the only host code on the provider PYTHONPATH
```

### Root resolution (`common/fm/core/paths.py`)

- `cvsuite_home()`: `CVSUITE_HOME`, else `$XDG_CACHE_HOME/cvsuite`, else `~/.cache/cvsuite`.
- `models_dir()`: `CVSUITE_MODELS_DIR`, else `<home>/models`.
- `hub_dir()`: `CVSUITE_HUB_DIR`, else `<home>/hub`.
- `providers_dir()`: `<home>/providers`.
- `user_hf_hub_dir()`: `FM_USER_HF_HUB`, else `HF_HUB_CACHE`, else `HUGGINGFACE_HUB_CACHE`, else `$HF_HOME/hub`, else `~/.cache/huggingface/hub`; `None` when that is cvsuite's own hub.
- `model_dir(root, model_id)`: `<root>/<org>/<name>`.
- `shared_snapshot(model_id, revision=None, require_patterns=None)`: the user's snapshot directory when it is complete, else `None`.
- `is_usable_model_dir(path, revision=None, require_patterns=None)`, `is_complete_snapshot(snapshot, require_patterns=None)`.
- `read_model_marker(path)`, `write_model_marker(path, *, revision, requested, full)`, `model_dir_revision(path)`.
- `hf_repo_cache_dir(root, model_id)`, `resolve_cached_hf_snapshot(repo_cache_dir, revision=None)`: reading the user's HF cache.

Environment inputs may come from the process environment or an upward-searched `.env`: `CVSUITE_HOME`, `CVSUITE_MODELS_DIR`, `CVSUITE_HUB_DIR`, `XDG_CACHE_HOME`, `HF_HUB_CACHE`, `HUGGINGFACE_HUB_CACHE`, `HF_HOME`.

### Model resolution

`materialize_hf_model_source(model_id, *, models_dir, caller_cwd=None, revision=None, allow_patterns=None, share=True)` resolves in this order:

1. An existing local path, or an id without `/`: passed through to the library.
2. `<models>/<org>/<name>` is usable: use it.
3. Nothing at that path: link the user's complete snapshot when `share` is true.
4. Otherwise download into that folder.

The returned `HFModelSource` carries `load_arg` (the folder), `revision`, `local_files_only=True` and `snapshot_path`. `materialize_hf_file(repo_id, filename, *, models_dir, ...)` resolves one file through the same steps.

A shared snapshot is complete when every `allow_patterns` entry matches an existing file. Without patterns it needs no broken link, at least one weight file, and every shard named by its `*.index.json` files.

### Downloads

The commit is resolved with `HfApi().model_info`, then `snapshot_download(local_dir=<models>/<org>/<name>)` writes plain files into the final folder. Every file the repo lists (filtered by `allow_patterns`) must exist afterwards. The marker is written last, so a folder without one is resumed by the next run. A folder completed at another commit is removed before the download.

### Cache core (`common/cache/core.py`)

`resolve_cache_root()`, `resolve_providers_dir()`, `resolve_models_dir()`, `resolve_hub_dir()`, `resolve_user_hf_hub()`, `describe_provider_cache(provider_dir)`, `list_provider_caches(providers=None)`, `describe_models(models_root=None)` returning `ModelCacheInfo` / `ModelInfo` (`state` is `owned`, `shared` or `partial`), `missing_providers(requested, infos)`, `format_size(...)`, `plan_purge(infos, part=..., models=None)`, `apply_purge(actions)`.

### Commands

See [common cli](cli.md) for flags. `cache-path` prints the root, models dir, hub, providers dir and detected Hugging Face cache. `cache-list` prints the roots, one row per model with its state, the hub size, then per-provider `venv_size`, `weights_size`, `pkgs_size`, `total_size`. `cache-purge` plans with `plan_purge` and applies with `apply_purge`.

### Managed environment setup

- A local provider's runtime is `<providers_dir>/<provider>/venv`. Setup runs `bash common/fm/providers/setup_venv/<provider>.sh <venv_dir>`, with CUDA torch version and index variables set for CUDA-oriented shared-environment providers.
- Scripts derive their paths from `dirname "$VENV_DIR"`, so the layout above is part of their contract. The runtime assumes the finished venv has `bin/python`.
- Upstream git checkouts go in `pkgs/`, never inside the venv.
- Scripts are declared as `package-data` in `pyproject.toml`.
- `paddleocr.sh` defaults `PADDLE_PDX_MODEL_SOURCE` to `BOS` unless the caller overrides it.

## Constraints

- Nothing MUST be written inside the installed package.
- Roots MUST be resolved from a snapshot of the environment taken when `paths.py` is imported.
- The canonical root MUST be whatever `FMRunner` resolves; cache commands use the same resolution.
- `FMRunner` MUST set `HF_HUB_CACHE`, `HUGGINGFACE_HUB_CACHE` and `TORCH_HOME` in the provider environment, because libraries read them at import.
- Model folders MUST hold the files themselves, with no links into a Hugging Face blob store.
- A snapshot in the user's cache MUST be linked only when it is complete at the requested revision. cvsuite MUST NOT write into a cache it does not own.
- A caller that edits model files MUST pass `share=False`.
- An owned folder MUST be loaded only when its marker matches the requested revision and either covers the whole repo or every requested pattern is present.
- A shared link that no longer resolves to a complete snapshot MUST be unlinked and refetched. The link target MUST NOT be deleted.
- A download that leaves a listed file missing MUST raise, and MUST NOT write the marker.
- Purge MUST NOT follow a symlink. Shared entries are unlinked, and `apply_purge` MUST refuse any path that does not resolve inside `cvsuite_home()`.
- Shared models MUST report size `0`.
- `--part models` MUST reject provider names and require `--all`. It removes the model entries and the hub. `--all` and explicit provider names MUST be mutually exclusive.
- Alias normalization MUST apply to cache operations (`minicpm-v` targets `minicpm_v`).
- `cache-purge` MUST require confirmation for non-dry-run deletion unless `--yes` is given.
- Purging a part MUST remove only that subtree and the parent directories it empties. Purging all parts removes the provider directory, and empty `hub/`, `models/`, `providers/` and root directories.
- `--part venv` MUST preserve `pkgs/`, so a rebuilt venv reuses existing checkouts.
- Missing requested provider caches MUST cause `SystemExit` in listing and purge.
- There is no migration from earlier layouts or the old in-package `.cache`; leftover directories are the user's to delete.
- Tests: `common/tests/test_cache_commands.py`, `test_fm_paths.py`, `test_fm_hub_share.py`.

## History

- [Central model cache](../logs/2026-09-20_central-model-cache.md): why weights are centralized and Hugging Face downloads reused.
- [Isolated provider environments](../logs/2026-09-20_isolated-provider-environments.md): why each local provider has its own venv.
- [Plain model folders](../logs/2026-12-04_plain-model-folders.md): why models left the Hugging Face cache layout and the staged download.
