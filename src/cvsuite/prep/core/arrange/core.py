import contextlib
import tempfile
from pathlib import Path

from ..actions import apply_actions
from ..config import ArrangeConfig
from ..fs import is_image, require_image_source
from ..logging import Logger
from ..manifest import emit_prep_manifest

from .ops import (
    apply_exact_dedup,
    apply_perceptual_dedup,
    apply_flatten,
    apply_rename_seq,
    build_existing_hashes,
    build_existing_phashes,
    build_actions,
    build_entries,
    next_sequence_id,
    route_non_images,
    source_files,
)
from ..process.vsample import is_video


def _workdir(config: ArrangeConfig):
    """Where archives unpack: beside `dst`, so `--link-mode hard` and `move` stay on its filesystem. A dry run uses the system temp folder."""
    if not config.unzip:
        return contextlib.nullcontext()
    if config.dry_run:
        return tempfile.TemporaryDirectory(prefix="cvsuite-unzip-")
    config.dst.parent.mkdir(parents=True, exist_ok=True)
    return tempfile.TemporaryDirectory(prefix=".cvsuite-unzip-", dir=config.dst.parent)


def run_arrange_core(config: ArrangeConfig) -> None:
    require_image_source(config.src, allow_video=True, allow_archive=config.unzip)
    logger = Logger(verbose=config.verbose)
    existing_hashes = build_existing_hashes(config.dst, logger) if config.dedup_mode == "exact" else None
    existing_phashes = build_existing_phashes(config.dst, logger) if config.dedup_mode == "perceptual" else None
    with _workdir(config) as workdir:
        files = source_files(config, Path(workdir) if workdir else None)
        if not any(is_image(path) or is_video(path) for path, _ in files):
            raise SystemExit(f"No images found in source: {config.src}")
        entries = build_entries(files, logger)
        apply_flatten(entries, config.flatten)
        skipped_duplicates = 0
        if config.dedup_mode == "exact":
            skipped_duplicates = apply_exact_dedup(entries, logger, existing_hashes)
        elif config.dedup_mode == "perceptual":
            skipped_duplicates = apply_perceptual_dedup(entries, logger, config.perceptual_threshold, existing_phashes)
        route_non_images(entries, config.non_image)
        if config.rename_seq:
            apply_rename_seq(entries, config.flatten, next_sequence_id(config.dst, config.flatten))
        actions = build_actions(config, entries)
        apply_actions(actions, config.link_mode, config.dry_run, logger)
    if config.manifest and not config.dry_run:
        emit_prep_manifest(config, "arrange", stats={"skipped_duplicates": skipped_duplicates})
