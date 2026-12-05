# Changelog

Versions follow [semver](https://semver.org). While the major version is 0, a minor release may break the command line.

## 0.2.0 - 2026-12-05

### Breaking

- Models are stored as plain folders in `$CVSUITE_HOME/models/<org>/<name>/`. Models downloaded by an earlier release into `hub/models--*` are downloaded again; delete the old folders to reclaim the space. `CVSUITE_HUB_DIR` no longer moves the model weights: set `CVSUITE_MODELS_DIR`.
- `cache-purge --part hub` is replaced by `--part models`, which removes the models and the hub. The `cache-list --json` and `cache-path --json` keys change to match.
- `label audit --thresholds` is gone. It never had an effect.
- The `eda` extra is gone: `matplotlib` is installed with the package. Replace `cv-suite[eda]` with `cv-suite`.
- `prep process --resize-mode square` requires `--square-mode`.
- A provider that cannot process a record (missing or unreadable image, failed inference) stops the run with an error. It used to log a warning, mark the record done and exit 0.
- `to-yolo` and `to-coco` refuse to write into a folder whose `data.yaml` describes the source.
- A YOLO image folder listed under several splits is read once.
- A pose export needs the same keypoint count on every instance.
- `--config` files take effect: options resolve as provider defaults, then the file, then the flags you pass.

### Changed results

- Instance segmentation instances are counted once, so `split` can assign images differently for the same data and seed.
- `ops make-negatives` never shrinks a window, so its negatives differ.
- `--num-images` with a seed gives different images, and `flux2_klein` and `qwen_image_edit` follow the source size.
- Runs with `--config` use the values in the file.
- `prep orient` keeps the source JPEG quality, so rotated files differ.

### Fixed

- Downloads with `huggingface_hub` 2.x kept losing their large weight files, ending in "does not appear to have a file named model.safetensors".
- `--device auto`, the default of `label ground`, works on every local provider. Providers without managed placement run on the GPU when available and on the CPU otherwise.
- A partial model in your Hugging Face cache is no longer shared, and OVIS and LocateAnything no longer patch code inside that cache.
- InternVL and MiniCPM-V apply their remote code patches to the loaded classes.
- SAM3 keeps library downloads in the shared hub.

Files and annotations that were lost without an error:

- `--overwrite` through a symbolic link can no longer remove the source images.
- `prep arrange`, `process` and `sample` keep files that share a name, and `process --transfer move` never deletes a source whose output was overwritten or is itself.
- `label filter` keeps pose boxes, and `ops rebox` yields pose boxes, which `to-yolo` writes as pose labels, or also as detections with `--task det`.
- `to-coco` keeps boxes that have no polygon, and refuses pose datasets, which it wrote without keypoints.
- LabelMe round trips no longer bring back removed shapes or duplicate rectangles and points, and `remap-classes` renames keypoints with their class.
- YOLO reading covers every folder of a list-valued split, `valid/` without `data.yaml`, and two-value keypoints.
- A question answered `0` or `false` keeps its answer.
- `class infer` predictions apply after `--from multi-class`.
- Instance segmentation is counted once per instance in `split` and `eda`, and `eda` groups with similar names get separate folders.
- `label to-results` keeps one file per record when stems repeat.
- Rotated JPEGs keep their quality in `prep orient`.
- PaddleOCR texts stay with their own boxes.

Commands that failed or ignored flags:

- `prep arrange --unzip` extracts `.zip` and `.tar` archives found under the source.
- `flux2_klein` and `qwen_image_edit` follow the size of the source image, and `--num-images` with a seed gives different images.
- `.yml` and `.json` prompt files are read as files.
- The `clip` provider downloads one copy of its weights (3.9 GB) in place of all four (15.8 GB).
- Closing the preview window of `inspect` or `--preview` exits cleanly.
- `vlm inspect --split train` shows records of splits such as `train2014`.
- `to-yolo` writes `kpt_shape` for pose datasets, and its `data.yaml` names the task that the plain `labels/` folder holds.
- Class folders that repeat file names with different images read as single-label.
- `gen edit` finds the originals of a manifest source.
- `label filter train-logistic` writes its results beside `--out-config`, and `--with-rgb` reads the real image colors.
- `prep process --resize-mode square` writes squares, and `ops make-negatives` never shrinks a window.
- `class infer --provider deep_orientation` runs.
- `dim_edit` and `paddleocr --device gpu` no longer rebuild their environment over packages they never install.
- In a wheel install, provider environments no longer import the packages of the environment running `cvsuite`.
- PaliGemma loads with `--precision nf4`, and `flux2_klein` no longer offers it.

### Added

- `CVSUITE_MODELS_DIR` moves the model folders.

## 0.1.0 - 2026-11-06

### Breaking

- `--hardlink` is gone from `label to-coco`, `to-labelme`, `to-yolo`, `class sample`, `class to-class-dir`, `vlm to-json` and `vlm to-vqa-style`. Use `--link-mode {copy,hard,sym}`. A failed link raises. `prep sample` takes `--link-mode {copy,hard}` in place of `--hardlink`.
- The split flags `--val-frac`, `--test-frac`, `--seed`, `--preserve-splits` and `--randomized` are gone from the output commands. Assign splits with the `split` transform before the output command.
- An output refuses a destination that an earlier run filled, with `FileExistsError`. Pass `--overwrite` to replace it. Reruns no longer write `_1`, `_2` copies beside the first output.
- `to-yolo --task det` raises on a dataset that holds only polygons unless `--boxes-from-polygons` is given.
- The dataset metadata key `meta["sample"]` is replaced by the ordered list `meta["steps"]`.

### Changed results

- Outputs keep the split each record carries. A dataset that arrives with train and val folders keeps them, where an output used to flatten and reassign them.
- The COCO reader keeps images that carry no annotations.
- `gen to-dst` copies the original source images by default instead of hardlinking them. Pass `--link-mode hard` for the old behavior.

### Added

- Chained transforms: a run applies any number of transforms left to right before one output command.
- Transforms `split` (groups, strata, cross-validation folds, pinned splits), `select` and `remap-classes`, shared by `label` and `class`.
- `--stratify-by` for `sample`, `--folds` for `split`, `--images-dir` for COCO sources, `--boxes-from-polygons` for `to-yolo`, `--overwrite` and `--link-mode` on the outputs that write images.
- The `eda` branch, with image table, structure, health, split and leak sections, written as figures and tables by `eda to-report`. It needs `pip install "cv-suite[eda]"`.
- Layered `--help`: the branches, the commands of one branch with ingest options and examples, and the flags of one command.

## 0.0.1 - 2026-09-10

Initial public release: the `label`, `class`, `vlm`, `gen`, `prep` and `common` branches with their shared dataset, format adapters and isolated foundation-model runtime.
