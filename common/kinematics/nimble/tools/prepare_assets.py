"""Prepare CPU NumPy pickle assets from the official NIMBLE download archive."""

import os
import sys

sys.path.insert(0, os.getcwd())

import io
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Any, IO
from zipfile import ZipFile

import numpy as np
import torch

from ProjectPathManager import PROJECT_PATH_MANAGER

__all__ = ["prepare_assets"]


def _load_cpu_storage(data: bytes) -> Any:
    return torch.load(io.BytesIO(data), map_location="cpu", weights_only=False)


class _CpuUnpickler(pickle.Unpickler):
    """Map embedded Torch storages in the upstream pickle to CPU."""

    def find_class(self, module: str, name: str) -> Any:
        if module == "torch.storage" and name == "_load_from_bytes":
            return _load_cpu_storage
        return super().find_class(module, name)


def _read_pickle(stream: IO[bytes]) -> Any:
    return _CpuUnpickler(stream).load()


def _numpy(value: Any) -> np.ndarray:
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def _save_pickle(path: Path, data: dict) -> None:
    with path.open("wb") as stream:
        pickle.dump(data, stream, protocol=pickle.HIGHEST_PROTOCOL)


def prepare_assets(archive_path: str | Path, output_dir: str | Path) -> None:
    """Convert official assets to independently loaded geometry and tool files.

    Geometry displacements and collision distances become metres. PCA coefficient
    statistics, joint regression, weights, and vertex order retain upstream
    values. CUDA storages are removed from the resulting NumPy-only dictionaries.

    Parameters
    ----------
    archive_path : str or Path
        Downloaded ZIP containing the official ``assets/`` directory.
    output_dir : str or Path
        Destination directory, normally ``PROJECT_PATH_MANAGER.nimble_model_dir``.
        The five named runtime pickle files are overwritten.

    Side Effects
    ------------
    Reads the trusted upstream pickle files and writes the runtime assets.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    with ZipFile(archive_path) as archive:
        with archive.open("assets/NIMBLE_DICT_9137.pkl") as stream:
            raw = _read_pickle(stream)
        total_vertices = raw["vert"].shape[0]
        skin_start = raw["skin_v_sep"] % total_vertices
        geometry = {
            "verts_template": _numpy(raw["vert"]) * 0.001,
            "shapedirs": (
                _numpy(raw["shape_basis"]).T.reshape(total_vertices, 3, -1) * 0.001
            ),
            "shape_coeff_mean": _numpy(raw["shape_pm_mean"]),
            "shape_coeff_std": _numpy(raw["shape_pm_std"]),
            "posedirs": (
                _numpy(raw["all_pbs"]).reshape(total_vertices * 3, 171).T * 0.001
            ),
            "pose_basis": _numpy(raw["pose_basis"]),
            "pose_mean": _numpy(raw["pose_mean"]),
            "pose_coeff_mean": _numpy(raw["pose_pm_mean"]),
            "pose_coeff_std": _numpy(raw["pose_pm_std"]),
            "J_regressor": _numpy(raw["jreg_bone"]),
            "lbs_weights": _numpy(raw["all_sw"]),
            "bone_faces": _numpy(raw["bone_f"]),
            "muscle_faces": _numpy(raw["muscle_f"]),
            "skin_faces": _numpy(raw["skin_f"]),
            "bone_vertex_count": int(raw["bone_v_sep"]),
            "skin_vertex_start": int(skin_start),
        }
        _save_pickle(output_dir / "NIMBLE_GEOMETRY.pkl", geometry)
        _save_pickle(
            output_dir / "NIMBLE_COLLISION.pkl",
            {
                "skin_surface_mask": _numpy(raw["skin_v_surface_mask"]).astype(bool),
                "geodesic_distances": _numpy(raw["skin_v_gd"]) * 0.001,
                "skin_faces": geometry["skin_faces"],
                "muscle_faces": geometry["muscle_faces"],
            },
        )
        with archive.open("assets/NIMBLE_MANO_VREG.pkl") as stream:
            mapping = _read_pickle(stream)
        _save_pickle(
            output_dir / "NIMBLE_MANO_VREG.pkl",
            {
                "vertex_indices": geometry["skin_faces"][
                    _numpy(mapping["lmk_faces_idx"])
                ],
                "barycentric_weights": _numpy(mapping["lmk_bary_coords"]),
            },
        )
        del raw, geometry, mapping

        with archive.open("assets/NIMBLE_TEX_FUV.pkl") as stream:
            uv_lines = _read_pickle(stream)
        vertices_uv, faces_uv = [], []
        for line in uv_lines:
            tokens = line.split()
            if tokens and tokens[0] == "vt":
                vertices_uv.append([float(value) for value in tokens[1:3]])
            elif tokens and tokens[0] == "f":
                faces_uv.append(
                    [int(token.split("/")[1]) - 1 for token in tokens[1:]]
                )
        _save_pickle(
            output_dir / "NIMBLE_SKIN_UV.pkl",
            {
                "verts_uv": np.asarray(vertices_uv, dtype=np.float32),
                "faces_uv": np.asarray(faces_uv, dtype=np.int64),
            },
        )
        with archive.open("assets/NIMBLE_TEX_DICT.pkl") as stream:
            texture = _read_pickle(stream)
        _save_pickle(output_dir / "NIMBLE_TEXTURE.pkl", texture)


@dataclass(frozen=True)
class _RunConfig:
    archive_path: Path = (
        PROJECT_PATH_MANAGER.cache_root
        / "nimble_downloads"
        / "assets-20261110T085217Z-1-001.zip"
    )
    output_dir: Path = PROJECT_PATH_MANAGER.nimble_model_dir


if __name__ == "__main__":
    config = _RunConfig()
    prepare_assets(config.archive_path, config.output_dir)
    print(f"Prepared NIMBLE assets in {config.output_dir}")
