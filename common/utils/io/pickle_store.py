"""General-purpose pickle file IO helpers.

This module wraps :mod:`pickle` with explicit intent so callers do not reach
for raw ``pickle.dump`` / ``pickle.load`` scattered across the codebase. The
helpers here are deliberately thin: they keep pickle's single-object-stream
semantics and only add path existence checks, parent-directory creation, and a
mapping type assertion.

Design pillars
--------------
- **Fail-safe default**: :func:`dump_pickle` defaults to ``overwrite=False``
  so a stale target file is never silently clobbered.
- **Mapping-aware read**: :func:`load_mapping` rejects non-dict payloads so
  callers that expect a payload dictionary fail loudly instead of producing
  cryptic downstream errors.
- **No hidden conversions**: payloads are serialized verbatim; callers are
  responsible for tensor/array conversions before dumping. This keeps the
  boundary between ``pickle_store`` and the dataset/prediction code explicit.

Security note
-------------
Pickle deserialization executes arbitrary code. Only load files from trusted
locations; do not deserialize untrusted or publicly writable ``.pkl`` files.

Public symbols
--------------
- :func:`dump_pickle`, :func:`load_pickle`, :func:`load_mapping`
"""

from __future__ import annotations

import pickle
from collections.abc import Mapping
from pathlib import Path
from typing import Any

__all__ = ["dump_pickle", "load_pickle", "load_mapping"]


def dump_pickle(path: str | Path, payload: Any, *, overwrite: bool = False) -> Path:
    """Write a payload to a pickle file.

    Parameters
    ----------
    path : str or Path
        Target file path. Parent directories are created if needed.
    payload : any
        Object to serialize.
    overwrite : bool, default=False
        If False, raises ``FileExistsError`` when the file already exists.

    Returns
    -------
    Path
        The written file path.

    Raises
    ------
    FileExistsError
        If ``overwrite`` is False and ``path`` already exists.

    Side Effects
    ------------
    Creates parent directories and writes a ``.pkl`` file on disk.
    """

    path_obj = Path(path)
    if path_obj.exists() and not overwrite:
        raise FileExistsError(f"Refusing to overwrite existing file: {path_obj}")
    path_obj.parent.mkdir(parents=True, exist_ok=True)
    with path_obj.open("wb") as file:
        pickle.dump(payload, file, protocol=pickle.HIGHEST_PROTOCOL)
    return path_obj


def load_pickle(path: str | Path) -> Any:
    """Load an arbitrary object from a pickle file.

    Parameters
    ----------
    path : str or Path
        Path to the pickle file.

    Returns
    -------
    any
        Deserialized Python object.

    Raises
    ------
    FileNotFoundError
        If ``path`` does not exist.

    Notes
    -----
    Pickle deserialization executes arbitrary code. Only load from trusted
    locations.
    """

    path_obj = Path(path)
    if not path_obj.exists():
        raise FileNotFoundError(path_obj)
    with path_obj.open("rb") as file:
        return pickle.load(file)


def load_mapping(path: str | Path) -> dict[str, Any]:
    """Load a pickle file and verify it contains a mapping.

    Parameters
    ----------
    path : str or Path
        Path to the pickle file.

    Returns
    -------
    dict[str, Any]
        The dictionary stored in the pickle.

    Raises
    ------
    FileNotFoundError
        If ``path`` does not exist.
    TypeError
        If the deserialized content is not a mapping.
    """

    payload = load_pickle(path)
    if not isinstance(payload, Mapping):
        raise TypeError(
            f"Expected pickle mapping payload at {path}, got {type(payload).__name__}"
        )
    return dict(payload)
