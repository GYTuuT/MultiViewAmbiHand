"""Migrate stored OakInk frame identities to the physical JPEG tree paths.

Run this script from the repository root:

```
/home/gyting/miniconda3/envs/env_Pytorch_213/bin/python \
    data/scripts/migrate_oakink_h5_frame_names_to_jpg.py
```

OakInk source images were re-encoded from the ``image/stream_release_v2``
PNG tree into the ``image/stream_jpg`` JPEG clone and the PNG tree was
removed. Every stored frame identity — GroundTruth/Timestamp HDF5 frame
names and frame groups, split text files, per-frame prediction exports, and
POEMv2 OakInk run artifacts — is migrated in place so that a frame name is
the physical source-image relative path
``image/stream_jpg/<sequence>/<view_name>_<frame_id>.jpg``.

Each HDF5 update only relinks metadata: the ``stream_release_v2`` group
link under ``image`` is moved to ``stream_jpg``, every ``*.png`` leaf link
is renamed to ``*.jpg``, the ``metadata/frame_names`` / ``rows/frame_names``
string tables and the ``frame_group_template`` / ``image_path_template``
root attributes are rewritten. Payloads are never copied or recomputed.
Every step checks its precondition, so an interrupted migration resumes by
re-running the script; a completed file is left untouched.
"""

from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from h5py import Dataset, Group
from tqdm import tqdm

sys.path.insert(0, os.getcwd())

from common.utils.io import open_h5_readonly, open_h5_readwrite
from ProjectPathManager import PROJECT_PATH_MANAGER as PATH_MNG

_OLD_STREAM_DIR = "stream_release_v2"
_NEW_STREAM_DIR = "stream_jpg"
_OLD_FRAME_PREFIX = "image/stream_release_v2/"
_NEW_FRAME_PREFIX = "image/stream_jpg/"
_TEMPLATE_ATTRS = ("frame_group_template", "image_path_template")
_FRAME_NAME_DATASETS = ("metadata/frame_names", "rows/frame_names")


@dataclass(frozen=True)
class MigrationConfig:
    """Locate the OakInk artifacts whose frame identities are migrated."""

    annotation_dir: Path = PATH_MNG.oakink.annotation_dir
    perframe_output_dir: Path = PATH_MNG.perframe_output_dir
    poemv2_oakink_dir: Path = PATH_MNG.repo_root / "_rundir" / "POEMv2" / "OakInk"
    dataset_root: Path = PATH_MNG.oakink.root
    verify_sample_count: int = 64


@dataclass(frozen=True)
class MigrationSummary:
    """Count one migration pass over every configured artifact."""

    changed_h5: int
    skipped_h5: int
    changed_txt: int
    skipped_txt: int
    changed_json: int
    skipped_json: int


def migrate_frame_name(frame_name: str) -> str:
    """Map one legacy PNG-tree frame name onto the JPEG-tree image path."""

    if frame_name.startswith(_OLD_FRAME_PREFIX) and frame_name.endswith(".png"):
        return (
            _NEW_FRAME_PREFIX
            + frame_name[len(_OLD_FRAME_PREFIX) : -len(".png")]
            + ".jpg"
        )
    return frame_name


def migrate_h5(path: Path) -> bool:
    """Migrate one HDF5 artifact in place; report whether anything changed.

    Side Effects
    ------------
    Relinks the ``image/stream_release_v2`` group to ``image/stream_jpg``,
    renames ``*.png`` leaf links to ``*.jpg``, rewrites frame-name string
    tables and template root attributes, and rewrites the file in place.
    """

    changed = False
    with open_h5_readwrite(path) as store:
        file = store.file
        image_group = file.get("image")
        if isinstance(image_group, Group) and _OLD_STREAM_DIR in image_group:
            image_group.move(_OLD_STREAM_DIR, _NEW_STREAM_DIR)
            changed = True
        stream_group = file.get(f"image/{_NEW_STREAM_DIR}")
        if isinstance(stream_group, Group):
            progress = tqdm(
                desc=f"Relink frames [{path.name}]",
                unit="frame",
                ascii=True,
                dynamic_ncols=True,
            )
            try:
                changed = _rename_png_leaves(stream_group, progress) or changed
            finally:
                progress.close()
        for dataset_path in _FRAME_NAME_DATASETS:
            dataset = file.get(dataset_path)
            if isinstance(dataset, Dataset):
                changed = _rewrite_frame_names(dataset) or changed
        attrs = store.read_attrs("/")
        template_updates = {
            key: migrate_frame_name(value)
            for key in _TEMPLATE_ATTRS
            if isinstance(value := attrs.get(key), str)
            and _OLD_FRAME_PREFIX in value
        }
        if template_updates:
            store.set_attrs("/", template_updates)
            changed = True
    return changed


def _rename_png_leaves(group: Group, progress: tqdm) -> bool:
    """Rename ``*.png`` leaf links to ``*.jpg``; count every frame leaf.

    Frame-group payloads (``camera``, hand slots, ``obj``, observations)
    never contain nested ``*.png`` links, so already-renamed ``*.jpg``
    leaves are counted without being descended into.
    """

    renamed = False
    for key in list(group.keys()):
        if key.endswith(".png"):
            group.move(key, key[: -len(".png")] + ".jpg")
            renamed = True
            progress.update(1)
        elif key.endswith(".jpg"):
            progress.update(1)
        else:
            child = group.get(key)
            if isinstance(child, Group):
                renamed = _rename_png_leaves(child, progress) or renamed
    return renamed


def _rewrite_frame_names(dataset: Dataset) -> bool:
    """Rewrite one frame-name string table when any entry still migrates."""

    values = dataset[...]
    if values.dtype.kind not in ("O", "S", "U"):
        return False
    decoded = [
        item.decode("utf-8") if isinstance(item, bytes) else str(item)
        for item in values.reshape(-1)
    ]
    migrated = [migrate_frame_name(name) for name in decoded]
    if migrated == decoded:
        return False
    if values.dtype.kind == "S":
        rewritten = np.asarray(
            [name.encode("utf-8") for name in migrated], dtype=values.dtype
        )
    else:
        rewritten = np.asarray(migrated, dtype=object)
    dataset[...] = rewritten.reshape(values.shape)
    return True


def migrate_split_txt(path: Path) -> bool:
    """Migrate one split membership text file line by line."""

    text = path.read_text(encoding="utf-8")
    lines = text.split("\n")
    migrated = [migrate_frame_name(line) for line in lines]
    if migrated == lines:
        return False
    path.write_text("\n".join(migrated), encoding="utf-8")
    return True


def migrate_json(path: Path) -> bool:
    """Migrate frame-name strings inside one JSON artifact."""

    text = path.read_text(encoding="utf-8")
    if _OLD_FRAME_PREFIX not in text:
        return False
    payload = json.loads(text)
    payload = _migrate_json_value(payload)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return True


def _migrate_json_value(value: Any) -> Any:
    if isinstance(value, str):
        return migrate_frame_name(value)
    if isinstance(value, list):
        return [_migrate_json_value(item) for item in value]
    if isinstance(value, dict):
        return {key: _migrate_json_value(item) for key, item in value.items()}
    return value


def _h5_targets(config: MigrationConfig) -> list[Path]:
    return sorted(
        [
            *config.annotation_dir.glob("*.h5"),
            *config.perframe_output_dir.glob("*OakInk*.h5"),
            *config.poemv2_oakink_dir.rglob("*.h5"),
        ]
    )


def _txt_targets(config: MigrationConfig) -> list[Path]:
    return sorted((config.annotation_dir / "splits").rglob("*.txt"))


def _json_targets(config: MigrationConfig) -> list[Path]:
    return sorted(config.poemv2_oakink_dir.rglob("*.json"))


def migrate_all(config: MigrationConfig) -> MigrationSummary:
    """Migrate every configured OakInk artifact and summarize the pass."""

    changed_h5 = skipped_h5 = 0
    for path in _h5_targets(config):
        if migrate_h5(path):
            changed_h5 += 1
            tqdm.write(f"{path.name}: migrated")
        else:
            skipped_h5 += 1
            tqdm.write(f"{path.name}: already clean")
    changed_txt = skipped_txt = 0
    for path in _txt_targets(config):
        if migrate_split_txt(path):
            changed_txt += 1
        else:
            skipped_txt += 1
    changed_json = skipped_json = 0
    for path in _json_targets(config):
        if migrate_json(path):
            changed_json += 1
        else:
            skipped_json += 1
    return MigrationSummary(
        changed_h5=changed_h5,
        skipped_h5=skipped_h5,
        changed_txt=changed_txt,
        skipped_txt=skipped_txt,
        changed_json=changed_json,
        skipped_json=skipped_json,
    )


def _decode_frame_names(values: Any) -> list[str]:
    return [
        item.decode("utf-8") if isinstance(item, bytes) else str(item)
        for item in values.reshape(-1)
    ]


def verify_migration(config: MigrationConfig) -> None:
    """Assert no legacy frame identity survives and sampled images exist.

    Raises
    ------
    RuntimeError
        If any artifact still carries the PNG-tree frame identity, or a
        sampled migrated frame name has no physical image on disk.
    """

    for path in _h5_targets(config):
        with open_h5_readonly(path) as store:
            file = store.file
            image_group = file.get("image")
            if isinstance(image_group, Group) and _OLD_STREAM_DIR in image_group:
                raise RuntimeError(f"{path} still contains image/{_OLD_STREAM_DIR}")
            for dataset_path in _FRAME_NAME_DATASETS:
                dataset = file.get(dataset_path)
                if not isinstance(dataset, Dataset):
                    continue
                names = _decode_frame_names(dataset[...])
                stale = [n for n in names if n.startswith(_OLD_FRAME_PREFIX)]
                if stale:
                    raise RuntimeError(
                        f"{path}:{dataset_path} keeps {len(stale)} legacy names, "
                        f"e.g. {stale[0]}"
                    )
                _verify_sampled_images(config, path, names)
            attrs = store.read_attrs("/")
            for key in _TEMPLATE_ATTRS:
                value = attrs.get(key)
                if isinstance(value, str) and _OLD_FRAME_PREFIX in value:
                    raise RuntimeError(f"{path} keeps legacy {key}: {value}")
    for path in _txt_targets(config):
        text = path.read_text(encoding="utf-8")
        if _OLD_FRAME_PREFIX in text:
            raise RuntimeError(f"{path} keeps legacy frame-name lines")
    for path in _json_targets(config):
        text = path.read_text(encoding="utf-8")
        if _OLD_FRAME_PREFIX in text:
            raise RuntimeError(f"{path} keeps legacy frame-name strings")


def _verify_sampled_images(
    config: MigrationConfig, path: Path, names: list[str]
) -> None:
    if not names:
        return
    step = max(1, len(names) // config.verify_sample_count)
    for name in names[::step][: config.verify_sample_count]:
        image_path = config.dataset_root / name
        if not image_path.is_file():
            raise RuntimeError(f"{path} frame {name} has no image at {image_path}")


def main() -> None:
    """Run the configured migration pass and verify the result."""

    config = MigrationConfig()
    summary = migrate_all(config)
    verify_migration(config)
    print(
        f"HDF5 artifacts: {summary.changed_h5} migrated, "
        f"{summary.skipped_h5} already clean"
    )
    print(
        f"Split files: {summary.changed_txt} migrated, "
        f"{summary.skipped_txt} already clean"
    )
    print(
        f"JSON artifacts: {summary.changed_json} migrated, "
        f"{summary.skipped_json} already clean"
    )
    print("Verification passed: no legacy frame identities remain.")


if __name__ == "__main__":
    main()
