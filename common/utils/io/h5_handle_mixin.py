"""Process-safe mixin for HDF5-backed dataset readers.

PyTorch ``DataLoader`` launches workers with ``fork`` on Linux, so an h5py
file handle created in the parent process is inherited by every worker and
shares the same kernel file descriptor. The HDF5 C library keeps its own
metadata cache and internal locks per handle; concurrent reads from two
processes through the shared descriptor corrupt that state and can segfault.

:class:`ProcessLocalH5HandleMixin` solves this by keeping the handle lazy and
per-process:

- The handle is opened only on first use (via :attr:`h5_handle`), which
  normally happens *inside* a worker process, after the fork.
- The owning PID is recorded; if the object is reused from a different PID
  (e.g. a re-pickled dataset), the handle is reopened.
- :meth:`__getstate__` drops the handle before pickling so it is never sent
  across process boundaries through the pickle stream.

Subclasses are responsible for setting ``self.annotation_h5_path`` (a path to
an existing HDF5 file) and calling ``super().__init__()`` before the first
:attr:`h5_handle` access. Everything else (schema, metadata keys, frame
decoding) stays dataset-specific.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from .h5_store import H5ReadOnlyStore, open_h5_readonly

__all__ = ["ProcessLocalH5HandleMixin"]


class ProcessLocalH5HandleMixin:
    """Mixin granting a process-isolated, lazily opened read-only H5 handle.

    Designed to be mixed into dataset readers that back their per-frame or
    per-sample annotations with a single HDF5 file. The mixin owns *only*
    the handle lifecycle (open / reopen / close / drop-before-pickle); it
    does not assume anything about the HDF5 schema or the reader's other
    state, so it composes cleanly with dataset-specific subclasses.

    Attributes
    ----------
    annotation_h5_path : Path
        Path to the HDF5 file backing this reader. Must be set by the
        subclass before the first :attr:`h5_handle` access.
    h5_handle : H5ReadOnlyStore
        Lazily opened read-only handle valid for the calling process.

    Notes
    -----
    Names are deliberately specific (``h5_handle`` / ``close_h5_handle``) so
    they do not collide with a subclass's own private helpers or other
    ``close`` methods.
    """

    annotation_h5_path: Path

    def __init__(self, annotation_h5_path: str | Path) -> None:
        """Bind the HDF5 path and initialize empty handle bookkeeping.

        Parameters
        ----------
        annotation_h5_path : str or Path
            Path to the HDF5 file backing the reader. The file is not opened
            here; see :attr:`h5_handle`.
        """

        self.annotation_h5_path = Path(annotation_h5_path)
        self._h5_handle: H5ReadOnlyStore | None = None
        self._h5_handle_pid: int | None = None

    def __getstate__(self) -> dict[str, Any]:
        """Drop the process-local HDF5 handle before pickling.

        Ensures the handle is never serialized across a process boundary by
        the pickle stream, which is how ``DataLoader(spawn)`` ships the
        dataset to workers. Workers reopen lazily on first use.
        """

        self.close_h5_handle()
        state = self.__dict__.copy()
        state["_h5_handle"] = None
        state["_h5_handle_pid"] = None
        return state

    def __del__(self) -> None:
        """Close the process-local HDF5 handle during object cleanup."""

        try:
            self.close_h5_handle()
        except Exception:
            pass

    def close_h5_handle(self) -> None:
        """Close the process-local HDF5 handle if one is open."""

        if self._h5_handle is not None:
            self._h5_handle.close()
            self._h5_handle = None
            self._h5_handle_pid = None

    @property
    def h5_handle(self) -> H5ReadOnlyStore:
        """Lazily opened HDF5 handle for the current process.

        On the first access in a process the file is opened and the owning
        PID is recorded. If the object later resurfaces in a process with a
        different PID (forked child whose dataset was constructed in the
        parent, re-pickled object, etc.), the stale handle is closed and a
        fresh one is opened so that no handle is ever shared across a fork
        boundary.

        Returns
        -------
        H5ReadOnlyStore
            An opened read-only store valid for the calling process.
        """

        current_pid = os.getpid()
        if self._h5_handle is None or self._h5_handle_pid != current_pid:
            self.close_h5_handle()
            self._h5_handle = open_h5_readonly(self.annotation_h5_path)
            self._h5_handle.__enter__()
            self._h5_handle_pid = current_pid
        return self._h5_handle
