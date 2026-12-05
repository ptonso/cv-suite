from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Tuple

# Snapshot of the environment as it looked before provider code or libraries mutated it, so
# root resolution never depends on what ran first.
_ENV_AT_IMPORT: Dict[str, str] = dict(os.environ)

MODEL_MARKER_NAME = ".cvsuite.json"
WEIGHT_SUFFIXES = frozenset({".safetensors", ".bin", ".pt", ".pth", ".ckpt", ".gguf", ".h5", ".msgpack", ".onnx", ".ts"})


def _dotenv_search_roots() -> List[Path]:
    roots: List[Path] = []
    for raw in (os.environ.get("FM_CALLER_CWD"), str(Path.cwd())):
        if not raw:
            continue
        path = Path(raw).expanduser().resolve()
        if path not in roots:
            roots.append(path)
    return roots


def _dotenv_candidates() -> List[Path]:
    candidates: List[Path] = []
    seen: set[Path] = set()
    for root in _dotenv_search_roots():
        for base in (root, *root.parents):
            env_path = base / ".env"
            if env_path in seen:
                continue
            seen.add(env_path)
            if env_path.is_file():
                candidates.append(env_path)
    return candidates


def _parse_dotenv_line(line: str) -> Tuple[str, str] | None:
    text = str(line).strip()
    if not text or text.startswith("#"):
        return None
    if text.startswith("export "):
        text = text[len("export ") :].lstrip()
    if "=" not in text:
        return None
    key, raw_value = text.split("=", 1)
    key = key.strip()
    if not key or any(ch.isspace() for ch in key):
        return None
    value = raw_value.strip()
    if not value:
        return key, ""
    if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
        return key, value[1:-1]
    if " #" in value:
        value = value.split(" #", 1)[0].rstrip()
    return key, value


def _load_dotenv_values(path: Path) -> Dict[str, str]:
    values: Dict[str, str] = {}
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except Exception:
        return values
    for line in lines:
        parsed = _parse_dotenv_line(line)
        if parsed is None:
            continue
        key, value = parsed
        values.setdefault(key, value)
    return values


def iter_env_var_candidates(
    keys: Sequence[str],
    env: Mapping[str, str] | None = None,
) -> Iterable[Tuple[str, str, str]]:
    source_env = os.environ if env is None else env
    seen: set[str] = set()
    for key in keys:
        value = str(source_env.get(key) or "").strip()
        if value and value not in seen:
            seen.add(value)
            yield key, value, f"environment variable {key}"
    for env_path in _dotenv_candidates():
        values = _load_dotenv_values(env_path)
        for key in keys:
            value = str(values.get(key) or "").strip()
            if value and value not in seen:
                seen.add(value)
                yield key, value, f"{env_path} ({key})"


def _snapshot_env_path(*keys: str) -> Path | None:
    for _key, value, _source in iter_env_var_candidates(keys, env=_ENV_AT_IMPORT):
        return Path(value).expanduser()
    return None


def cvsuite_home() -> Path:
    """Root of everything cvsuite caches: models, provider runtimes and provider artifacts."""

    explicit = _snapshot_env_path("CVSUITE_HOME")
    if explicit is not None:
        return explicit
    xdg_cache = _snapshot_env_path("XDG_CACHE_HOME")
    if xdg_cache is not None:
        return xdg_cache / "cvsuite"
    return Path.home() / ".cache" / "cvsuite"


def models_dir() -> Path:
    """Model repos as plain `<org>/<name>` folders."""

    explicit = _snapshot_env_path("CVSUITE_MODELS_DIR")
    if explicit is not None:
        return explicit
    return cvsuite_home() / "models"


def hub_dir() -> Path:
    """Hugging Face cache, in standard hub layout, for whatever third-party libraries fetch on their own."""

    explicit = _snapshot_env_path("CVSUITE_HUB_DIR")
    if explicit is not None:
        return explicit
    return cvsuite_home() / "hub"


def providers_dir() -> Path:
    return cvsuite_home() / "providers"


def user_hf_hub_dir() -> Path | None:
    """The user's own Hugging Face hub cache, or None when it is cvsuite's own hub.

    FMRunner points the provider's HF_HUB_CACHE at cvsuite's hub, so it hands the user's
    cache over in FM_USER_HF_HUB.
    """

    resolved = _snapshot_env_path("FM_USER_HF_HUB", "HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE")
    if resolved is None:
        hf_home = _snapshot_env_path("HF_HOME")
        resolved = (hf_home / "hub") if hf_home is not None else Path.home() / ".cache" / "huggingface" / "hub"
    if _same_path(resolved, hub_dir()):
        return None
    return resolved


def _same_path(left: Path, right: Path) -> bool:
    try:
        return left.resolve() == right.resolve()
    except OSError:
        return left == right


def _hf_repo_cache_dir_name(model_id: str) -> str:
    return f"models--{model_id.replace('/', '--')}"


def hf_repo_cache_dir(cache_root: Path, model_id: str) -> Path:
    return cache_root / _hf_repo_cache_dir_name(model_id)


def resolve_cached_hf_snapshot(repo_cache_dir: Path, revision: str | None = None) -> tuple[Path | None, str | None]:
    snapshots_dir = repo_cache_dir / "snapshots"

    def _is_valid_snapshot(path: Path) -> bool:
        if not path.is_dir():
            return False
        try:
            next(path.iterdir())
        except (OSError, StopIteration):
            return False
        return True

    if revision:
        snapshot_dir = snapshots_dir / revision
        return (snapshot_dir, revision) if _is_valid_snapshot(snapshot_dir) else (None, None)

    ref_path = repo_cache_dir / "refs" / "main"
    try:
        cached_revision = ref_path.read_text(encoding="utf-8").strip()
    except OSError:
        cached_revision = ""
    if cached_revision:
        snapshot_dir = snapshots_dir / cached_revision
        if _is_valid_snapshot(snapshot_dir):
            return snapshot_dir, cached_revision

    if not snapshots_dir.is_dir():
        return None, None

    candidates: list[Path] = []
    for child in snapshots_dir.iterdir():
        if _is_valid_snapshot(child):
            candidates.append(child)
    if not candidates:
        return None, None

    def _sort_key(path: Path) -> tuple[int, str]:
        try:
            mtime_ns = int(path.stat().st_mtime_ns)
        except OSError:
            mtime_ns = 0
        return mtime_ns, path.name

    candidates.sort(key=_sort_key)
    snapshot_dir = candidates[-1]
    return snapshot_dir, snapshot_dir.name


def model_dir(root: Path, model_id: str) -> Path:
    org, name = model_id.split("/")
    return root / org / name


def is_complete_snapshot(snapshot: Path, require_patterns: Sequence[str] | None = None) -> bool:
    """Whether a snapshot cvsuite did not download is safe to load from.

    A user may well have fetched only part of a repo. Without `require_patterns` the
    snapshot needs a weight file and every shard its weight indexes name.
    """

    if require_patterns:
        matches = [list(snapshot.glob(pattern)) for pattern in require_patterns]
        return all(found and all(path.exists() for path in found) for found in matches)
    entries = list(snapshot.rglob("*"))
    if not all(path.exists() for path in entries):
        return False
    if not any(path.suffix in WEIGHT_SUFFIXES for path in entries):
        return False
    for index in snapshot.rglob("*.index.json"):
        shards = json.loads(index.read_text(encoding="utf-8")).get("weight_map", {}).values()
        if not all((index.parent / shard).exists() for shard in set(shards)):
            return False
    return True


def shared_snapshot(
    model_id: str,
    revision: str | None = None,
    require_patterns: Sequence[str] | None = None,
) -> Path | None:
    """The snapshot of `model_id` in the user's HF cache, only when it is complete."""

    user_hub = user_hf_hub_dir()
    if user_hub is None:
        return None
    snapshot, _revision = resolve_cached_hf_snapshot(hf_repo_cache_dir(user_hub, model_id), revision)
    if snapshot is None or not is_complete_snapshot(snapshot, require_patterns):
        return None
    return snapshot


def read_model_marker(path: Path) -> Dict[str, Any] | None:
    marker = path / MODEL_MARKER_NAME
    if not marker.is_file():
        return None
    return json.loads(marker.read_text(encoding="utf-8"))


def write_model_marker(path: Path, *, revision: str, requested: str | None, full: bool) -> None:
    payload = {"revision": revision, "requested": requested, "full": full}
    (path / MODEL_MARKER_NAME).write_text(json.dumps(payload), encoding="utf-8")


def model_dir_revision(path: Path) -> str:
    if path.is_symlink():
        return path.resolve().name
    return read_model_marker(path)["revision"]


def is_usable_model_dir(path: Path, revision: str | None = None, require_patterns: Sequence[str] | None = None) -> bool:
    """Whether `path` can be loaded as is.

    A symlink is a share and is judged by its content. An owned folder is judged by the
    marker written after a finished download, so an interrupted one is never loaded.
    """

    if path.is_symlink():
        return (
            path.is_dir()
            and revision in (None, path.resolve().name)
            and is_complete_snapshot(path, require_patterns)
        )
    marker = read_model_marker(path)
    if marker is None or revision not in (None, marker["revision"], marker["requested"]):
        return False
    if require_patterns:
        return all(any(path.glob(pattern)) for pattern in require_patterns)
    return marker["full"]
