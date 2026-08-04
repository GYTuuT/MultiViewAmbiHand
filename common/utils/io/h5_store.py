"""Safe, dataset-first HDF5 IO helpers.

This module exposes intent-specific constructors (``open_h5_readonly`` /
``create_h5_file`` / ``open_h5_readwrite`` / ``atomic_replace_h5``) instead of raw h5py
file modes, so callers cannot accidentally truncate or corrupt a store.

Design pillars
--------------
- **Dataset-first payload**: nested mappings are written as HDF5 groups and
  datasets; attributes are reserved for metadata and are never merged back
  into payload dictionaries read by :func:`read_h5_tree` / :func:`load_h5_tree`.
- **Atomic replacement**: :class:`AtomicH5Writer` writes a temporary file in
  the target directory, optionally fsyncs it, validates it, and
  ``os.replace``-moves it into place, so a serialization failure leaves the
  prior file untouched.
- **Finalization protocol**: mutable stores maintain the ``_h5store_finalized``
  root attribute; :func:`_validate_h5` rejects files that were not finalized
  cleanly.
- **Type round-tripping**: Python ``None`` / ``str`` / ``bytes`` / scalars /
  ``list`` / ``tuple`` / numpy arrays are tagged with ``_h5store_kind`` and
  ``_h5store_python_type`` attributes so they can be reconstructed on read
  (see :func:`_prepare_dataset_value` / :func:`_read_dataset_value`).

Public symbols
--------------
- :class:`DatasetCreationOptions` : explicit dataset creation options.
- :class:`H5ReadOnlyStore`, :class:`H5ReadWriteStore`, :class:`AtomicH5Writer`
  : context-managed store handles.
- :func:`open_h5_readonly`, :func:`create_h5_file`, :func:`open_h5_readwrite`,
  :func:`atomic_replace_h5` : intent-specific constructors.
- :func:`save_h5_tree`, :func:`load_h5_tree` : one-shot whole-tree IO.
- :func:`write_h5_tree`, :func:`read_h5_tree` : building blocks.
"""

from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import h5py
import numpy as np

__all__ = [
    "DatasetCreationOptions",
    "AtomicH5Writer",
    "H5ReadWriteStore",
    "H5ReadOnlyStore",
    "create_h5_file",
    "save_h5_tree",
    "load_h5_tree",
    "open_h5_readonly",
    "open_h5_readwrite",
    "read_h5_tree",
    "atomic_replace_h5",
    "write_h5_tree",
]


_ROOT_FINALIZED_ATTR = "_h5store_finalized"
_KIND_ATTR = "_h5store_kind"
_PY_TYPE_ATTR = "_h5store_python_type"

_KIND_ARRAY = "array"
_KIND_BYTES = "bytes"
_KIND_BYTES_BLOB = "bytes_blob"
_KIND_JSON = "json"
_KIND_NONE = "none"
_KIND_STR = "str"

_PY_LIST = "list"
_PY_NDARRAY = "ndarray"
_PY_NONE = "none"
_PY_NUMPY_SCALAR = "numpy_scalar"
_PY_SCALAR = "scalar"
_PY_TUPLE = "tuple"

ObjectPolicy = Literal["error", "json"]
AtomicFsyncPolicy = Literal["auto", "always", "never"]

_FSYNC_POLICIES: tuple[AtomicFsyncPolicy, ...] = ("auto", "always", "never")
_SLOW_FSYNC_FS_TYPES = frozenset({"9p", "v9fs", "drvfs"})
_LINUX_MOUNTINFO_PATH = Path("/proc/self/mountinfo")
_MOUNTINFO_ESCAPES = {"\\040": " ", "\\011": "\t", "\\012": "\n", "\\134": "\\"}


@dataclass(frozen=True)
class DatasetCreationOptions:
    """HDF5 dataset creation options forwarded to ``create_dataset``.

    Defaults are intentionally conservative: no implicit compression or
    chunking is enabled unless requested by the caller. Resizable or
    appendable datasets should provide ``maxshape`` and usually an explicit
    ``chunks``.

    Attributes
    ----------
    chunks : tuple[int, ...] or bool or None
        Chunk shape, or ``True`` for h5py auto-chunking. Required for any
        dataset that uses compression, filters, or ``maxshape``.
    maxshape : tuple[int | None, ...] or None
        Maximum per-axis shape; ``None`` per axis means unbounded. Enables
        :meth:`H5ReadWriteStore.append` and :meth:`H5ReadWriteStore.resize`.
    compression : str or None
        Compression filter name (e.g. ``"gzip"``, ``"lzf"``).
    compression_opts : Any
        Filter-specific option, e.g. gzip level in ``[0, 9]``. Ignored when
        ``compression`` is ``None``.
    shuffle : bool
        Enable the HDF5 shuffle filter. Default: ``False``.
    fletcher32 : bool
        Enable the Fletcher32 checksum filter. Default: ``False``.
    fillvalue : Any
        Fill value for uninitialized dataset regions. Default: ``None``.
    rdcc_nbytes : int or None
        Raw data chunk cache size in bytes.
    rdcc_nslots : int or None
        Number of chunk cache hash slots.
    rdcc_w0 : float or None
        Chunk preemption policy weight in ``[0, 1]``.
    """

    chunks: tuple[int, ...] | bool | None = None
    maxshape: tuple[int | None, ...] | None = None
    compression: str | None = None
    compression_opts: Any = None
    shuffle: bool = False
    fletcher32: bool = False
    fillvalue: Any = None
    rdcc_nbytes: int | None = None
    rdcc_nslots: int | None = None
    rdcc_w0: float | None = None


class H5ReadOnlyStore:
    """Read-only HDF5 store with lazy dataset and slice access.

    Wraps an ``h5py.File`` opened in ``"r"`` mode and exposes intent-specific
    accessors (``get_dataset`` / ``get_group`` / ``read`` / ``read_direct``)
    plus lazy handles so callers can slice or inspect metadata without
    materializing whole arrays.

    Parameters
    ----------
    path : str or Path
        Path to an existing HDF5 file.
    swmr : bool, default=False
        Open in Single-Writer/Multiple-Reader mode. Requires the file to have
        been written with ``libver="latest"``.

    Attributes
    ----------
    path : Path
        Absolute path to the file.

    Side Effects
    ------------
    Opens an HDF5 file handle tied to the context-manager lifetime.

    Raises
    ------
    FileNotFoundError
        If ``path`` does not exist (raised by h5py at context entry).
    RuntimeError
        If any accessor is used outside the ``with`` block.

    Notes
    -----
    ``swmr=True`` only configures the reader side; the writer must have
    switched the file into SWMR mode before readers attach.
    """

    def __init__(self, path: str | Path, *, swmr: bool = False) -> None:
        self.path = Path(path)
        self._swmr = bool(swmr)
        self._file: h5py.File | None = None

    def __enter__(self) -> H5ReadOnlyStore:
        """Open the file in read mode and return ``self``."""

        self._file = h5py.File(self.path, "r", libver="latest", swmr=self._swmr)
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        """Close the file handle on context exit."""

        self.close()

    @property
    def file(self) -> h5py.File:
        """Return the open h5py file handle, raising if closed."""

        if self._file is None:
            raise RuntimeError("H5 store is closed")
        return self._file

    def close(self) -> None:
        """Close the underlying HDF5 file if it is open."""

        if self._file is not None:
            self._file.close()
            self._file = None

    def __contains__(self, path: str) -> bool:
        """Return ``True`` if ``path`` exists in the file tree."""

        return path in self.file

    def get_dataset(self, path: str) -> h5py.Dataset:
        """Return a lazy ``h5py.Dataset`` handle without materializing data.

        Parameters
        ----------
        path : str
            Slash-separated dataset path.

        Returns
        -------
        h5py.Dataset
            Lazy dataset handle; call ``[()]`` or ``read()`` to materialize.

        Raises
        ------
        TypeError
            If ``path`` resolves to a group or committed type, not a dataset.
        """

        item = self.file[path]
        if not isinstance(item, h5py.Dataset):
            raise TypeError(f"{path!r} is not a dataset")
        return item

    def get_group(self, path: str = "/") -> h5py.Group | h5py.File:
        """Return a group handle, creating nothing.

        Parameters
        ----------
        path : str, default="/"
            Slash-separated group path; ``"/"`` returns the root file handle.

        Returns
        -------
        h5py.Group or h5py.File
            The resolved group (root ``h5py.File`` for ``"/"``).

        Raises
        ------
        TypeError
            If ``path`` resolves to a dataset or committed type, not a group.
        """

        item = self.file[path]
        if not isinstance(item, (h5py.Group, h5py.File)):
            raise TypeError(f"{path!r} is not a group")
        return item

    def read(
        self,
        path: str,
        selection: Any = None,
        *,
        asstr: bool = False,
        astype: Any = None,
    ) -> Any:
        """Read a full dataset or a NumPy-style slice.

        Parameters
        ----------
        path : str
            Dataset path.
        selection : Any, default=None
            NumPy-style index/slice. ``None`` reads the full dataset via ``[()]``.
        asstr : bool, default=False
            Read string datasets as Python ``str`` (UTF-8) instead of ``bytes``.
        astype : Any, default=None
            Cast the read view to ``astype`` before reading.

        Returns
        -------
        Any
            Materialized dataset value (numpy array or scalar).

        Raises
        ------
        ValueError
            If both ``asstr`` and ``astype`` are set.
        TypeError
            If ``path`` is not a dataset.
        """

        if asstr and astype is not None:
            raise ValueError("asstr and astype are mutually exclusive")
        dataset = self.get_dataset(path)
        view: Any
        if asstr:
            view = dataset.asstr()
        elif astype is not None:
            view = dataset.astype(astype)
        else:
            view = dataset
        return view[()] if selection is None else view[selection]

    def read_direct(
        self,
        path: str,
        dest: np.ndarray,
        source_sel: Any = None,
        dest_sel: Any = None,
    ) -> None:
        """Read directly into an existing NumPy array.

        Parameters
        ----------
        path : str
            Dataset path.
        dest : np.ndarray
            Destination array; shape must match the selected source region.
        source_sel : Any, default=None
            Source-side selection; ``None`` reads the whole dataset.
        dest_sel : Any, default=None
            Destination-side selection; ``None`` writes from the start.

        Raises
        ------
        TypeError
            If ``path`` is not a dataset.
        """

        self.get_dataset(path).read_direct(
            dest, source_sel=source_sel, dest_sel=dest_sel
        )

    def keys(self, path: str = "/") -> list[str]:
        """List group member names only; attributes are not payload keys.

        Parameters
        ----------
        path : str, default="/"
            Group path; ``"/"`` lists root members.

        Returns
        -------
        list[str]
            Sorted member names of the group.
        """

        return sorted(self.get_group(path).keys())

    def get_attrs(self, path: str = "/") -> h5py.AttributeManager:
        """Return the HDF5 attribute manager for a file, group, or dataset.

        Parameters
        ----------
        path : str, default="/"
            Node path; ``"/"`` returns the root attribute manager.

        Returns
        -------
        h5py.AttributeManager
            Attribute manager for direct get/set on metadata.
        """

        return self.file[path].attrs

    def read_attrs(self, path: str = "/") -> dict[str, Any]:
        """Materialize attributes for metadata inspection.

        Parameters
        ----------
        path : str, default="/"
            Node path.

        Returns
        -------
        dict[str, Any]
            Attribute values decoded to native Python types where possible.
        """

        return {
            str(key): _decode_attr(value)
            for key, value in self.get_attrs(path).items()
        }

    def to_dict(self, path: str = "/") -> dict[str, Any]:
        """Materialize a group payload into a nested dict, ignoring attributes.

        Parameters
        ----------
        path : str, default="/"
            Group path; ``"/"`` materializes the whole payload tree.

        Returns
        -------
        dict[str, Any]
            Nested dictionary mirroring the on-disk group/dataset tree.
        """

        return read_h5_tree(self, path)


class H5ReadWriteStore(H5ReadOnlyStore):
    """Read-write HDF5 store with dataset/group mutation and append support.

    Construct this through :func:`create_h5_file`, :func:`open_h5_readwrite`, or
    :func:`atomic_replace_h5`. The internal ``"w"`` mode is only used for
    temporary files managed by :class:`AtomicH5Writer`.

    Parameters
    ----------
    path : str or Path
        Target file path. Parent directories are created on context entry.
    mode : {"x", "r+", "w"}
        ``"x"`` creates a new file and fails if it exists; ``"r+"`` opens an
        existing file for in-place updates; ``"w"`` truncates (used only for
        temporary atomic-write files).
    swmr : bool, default=False
        Reserved for symmetry with :class:`H5ReadOnlyStore`; mutable stores
        open with ``track_order=True`` and ``libver="latest"``.

    Attributes
    ----------
    path : Path
        Absolute path to the file.

    Side Effects
    ------------
    - Creates or truncates an HDF5 file on disk at context entry.
    - Initializes root ``_h5store_finalized`` when absent; sets it to ``True``
      and flushes on clean exit.
    - On exception in ``"x"`` mode, deletes the partially written file.

    Raises
    ------
    FileExistsError
        If ``mode="x"`` and the file already exists (raised by h5py).
    FileNotFoundError
        If ``mode="r+"`` and the file does not exist (raised by h5py).
    """

    def __init__(
        self, path: str | Path, *, mode: Literal["x", "r+", "w"], swmr: bool = False
    ) -> None:
        super().__init__(path, swmr=swmr)
        self._mode = mode

    def __enter__(self) -> H5ReadWriteStore:
        """Create parent dirs, open the file, and initialize root metadata."""

        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._file = h5py.File(
            self.path, self._mode, libver="latest", track_order=True
        )
        self._init_root_metadata()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        """Finalize and flush on success; clean up partial files on failure.

        On clean exit sets ``_h5store_finalized=True`` and flushes. On
        exception in ``"x"`` mode, closes and deletes the partial file so a
        failed ``create_h5_file`` leaves no orphan.
        """

        if exc_type is None and self._file is not None:
            self.file.attrs[_ROOT_FINALIZED_ATTR] = True
            self.flush()
        should_unlink = exc_type is not None and self._mode == "x"
        self.close()
        if should_unlink:
            self.path.unlink(missing_ok=True)

    def _init_root_metadata(self) -> None:
        """Initialize a non-finalized marker on the root."""

        if _ROOT_FINALIZED_ATTR not in self.file.attrs:
            self.file.attrs[_ROOT_FINALIZED_ATTR] = False

    def require_group(self, path: str) -> h5py.Group:
        """Create or open a group, creating intermediate groups as needed.

        Parameters
        ----------
        path : str
            Slash-separated group path; ``"."`` / ``".."`` segments are
            rejected.

        Returns
        -------
        h5py.Group
            The terminal group handle (existing or newly created).
        """

        group: h5py.Group | h5py.File = self.file
        for part in _split_group_path(path):
            group = group.require_group(part)
        return group  # type: ignore[return-value]

    def create_dataset(
        self,
        path: str,
        *,
        data: Any = None,
        shape: tuple[int, ...] | None = None,
        dtype: Any = None,
        options: DatasetCreationOptions = DatasetCreationOptions(),
        attrs: Mapping[str, Any] | None = None,
    ) -> h5py.Dataset:
        """Create a dataset with explicit HDF5 storage options.

        Parameters
        ----------
        path : str
            Dataset path; intermediate groups are created as needed.
        data : Any, default=None
            Initial data. If ``None``, ``shape`` and/or ``dtype`` must define
            the dataset.
        shape : tuple[int, ...] or None, default=None
            Dataset shape when ``data`` is ``None``.
        dtype : Any, default=None
            Dataset dtype.
        options : DatasetCreationOptions, default=DatasetCreationOptions()
            Chunking / compression / filter / cache options.
        attrs : Mapping[str, Any] or None, default=None
            User metadata attributes; keys starting with ``_h5store_`` are
            rejected.

        Returns
        -------
        h5py.Dataset
            The created dataset handle.

        Raises
        ------
        ValueError
            If ``data``, ``shape``, and ``dtype`` are all ``None``.
        """

        if data is None and shape is None and dtype is None:
            raise ValueError(
                "create_dataset requires at least one of data, shape, or dtype "
                "(otherwise the dataset shape/type would be undefined)"
            )
        parent, name = _parent_group(self.file, path, create=True)
        kwargs = _dataset_kwargs(options, data=data, shape=shape)
        dataset = parent.create_dataset(
            name, data=data, shape=shape, dtype=dtype, **kwargs
        )
        if attrs:
            _set_user_attrs(dataset, attrs)
        return dataset

    def require_dataset(
        self,
        path: str,
        *,
        shape: tuple[int, ...],
        dtype: Any,
        exact: bool = False,
        options: DatasetCreationOptions = DatasetCreationOptions(),
        attrs: Mapping[str, Any] | None = None,
    ) -> h5py.Dataset:
        """Open an existing compatible dataset or create it.

        Parameters
        ----------
        path : str
            Dataset path; intermediate groups are created as needed.
        shape : tuple[int, ...]
            Required dataset shape.
        dtype : Any
            Required dataset dtype.
        exact : bool, default=False
            Require exact dtype match instead of safe convertibility.
        options : DatasetCreationOptions, default=DatasetCreationOptions()
            Creation options used only when the dataset is newly created.
        attrs : Mapping[str, Any] or None, default=None
            User metadata attributes set on the dataset.

        Returns
        -------
        h5py.Dataset
            Existing or newly created dataset handle.
        """

        parent, name = _parent_group(self.file, path, create=True)
        kwargs = _dataset_kwargs(options, data=None, shape=shape)
        dataset = parent.require_dataset(
            name, shape=shape, dtype=dtype, exact=exact, **kwargs
        )
        if attrs:
            _set_user_attrs(dataset, attrs)
        return dataset

    def write(
        self, path: str, data: Any, selection: Any = None, *, flush: bool = True
    ) -> None:
        """Write a full dataset or a NumPy-style slice.

        Parameters
        ----------
        path : str
            Dataset path; must already exist.
        data : Any
            Value to write; broadcast against the selection.
        selection : Any, default=None
            NumPy-style index/slice; ``None`` writes the whole dataset.
        flush : bool, default=True
            Flush the dataset to disk after writing.

        Raises
        ------
        TypeError
            If ``path`` is not a dataset.
        """

        dataset = self.get_dataset(path)
        if selection is None:
            dataset[...] = data
        else:
            dataset[selection] = data
        if flush:
            dataset.flush()

    def write_direct(
        self,
        path: str,
        source: np.ndarray,
        source_sel: Any = None,
        dest_sel: Any = None,
        *,
        flush: bool = True,
    ) -> None:
        """Write directly from a NumPy array into a dataset.

        Parameters
        ----------
        path : str
            Dataset path; must already exist.
        source : np.ndarray
            Source array whose selected region is copied.
        source_sel : Any, default=None
            Source-side selection; ``None`` reads the whole ``source``.
        dest_sel : Any, default=None
            Destination selection; ``None`` writes from the start.
        flush : bool, default=True
            Flush the dataset to disk after writing.

        Raises
        ------
        TypeError
            If ``path`` is not a dataset.
        """

        dataset = self.get_dataset(path)
        dataset.write_direct(source, source_sel=source_sel, dest_sel=dest_sel)
        if flush:
            dataset.flush()

    def append(
        self, path: str, data: Any, *, axis: int = 0, flush: bool = True
    ) -> slice:
        """Append data along a resizable dataset axis.

        Parameters
        ----------
        path : str
            Dataset path; the dataset must have ``maxshape[axis]`` not fixed.
        data : Any
            Block to append; non-append axes must match the dataset shape.
        axis : int, default=0
            Axis along which to append; negative values index from the end.
        flush : bool, default=True
            Flush the dataset to disk after appending.

        Returns
        -------
        slice
            ``slice(old, new)`` describing the newly written index range along
            ``axis``.

        Raises
        ------
        ValueError
            If ranks differ, non-append shapes mismatch, the dataset is not
            resizable (``maxshape is None``), or the new size would exceed
            ``maxshape[axis]``.
        """

        dataset = self.get_dataset(path)
        array = np.asarray(data)
        if array.ndim != dataset.ndim:
            raise ValueError(
                f"append data rank {array.ndim} does not match dataset rank {dataset.ndim}"
            )
        axis = _normalize_axis(axis, dataset.ndim)
        for dim, (data_size, dataset_size) in enumerate(
            zip(array.shape, dataset.shape, strict=True)
        ):
            if dim != axis and data_size != dataset_size:
                raise ValueError(
                    f"append data shape {array.shape} is incompatible with dataset shape {dataset.shape}"
                )
        old_size = dataset.shape[axis]
        new_size = old_size + array.shape[axis]
        if dataset.maxshape is None:
            raise ValueError(
                f"dataset {path!r} is not resizable; append requires a maxshape"
            )
        max_size = dataset.maxshape[axis]
        if max_size is not None and new_size > max_size:
            raise ValueError(
                f"append would exceed maxshape on axis {axis}: {new_size} > {max_size}"
            )
        dataset.resize(new_size, axis=axis)
        selection = [slice(None)] * dataset.ndim
        selection[axis] = slice(old_size, new_size)
        dataset[tuple(selection)] = array
        if flush:
            dataset.flush()
        return slice(old_size, new_size)

    def resize(
        self,
        path: str,
        shape: tuple[int, ...] | None = None,
        *,
        axis: int | None = None,
        size: int | None = None,
        flush: bool = True,
    ) -> None:
        """Resize a dataset by full shape or by one axis.

        Parameters
        ----------
        path : str
            Dataset path.
        shape : tuple[int, ...] or None, default=None
            Full new shape. Mutually exclusive with ``axis`` / ``size``.
        axis : int or None, default=None
            Axis to resize (used with ``size``); negative indexes from end.
        size : int or None, default=None
            New size along ``axis``.
        flush : bool, default=True
            Flush the dataset to disk after resizing.

        Raises
        ------
        ValueError
            If neither ``shape`` nor (``axis``, ``size``) is provided, or if
            ``shape`` is combined with ``axis`` / ``size``.
        """

        dataset = self.get_dataset(path)
        if shape is None:
            if axis is None or size is None:
                raise ValueError("Provide either shape or both axis and size")
            dataset.resize(size, axis=_normalize_axis(axis, dataset.ndim))
        else:
            if axis is not None or size is not None:
                raise ValueError("shape cannot be combined with axis/size")
            dataset.resize(shape)
        if flush:
            dataset.flush()

    def set_attrs(self, path: str, attrs: Mapping[str, Any]) -> None:
        """Set user metadata attributes on a file, group, or dataset.

        Parameters
        ----------
        path : str
            Node path.
        attrs : Mapping[str, Any]
            Attribute values; keys starting with ``_h5store_`` are rejected.

        Raises
        ------
        ValueError
            If any key is reserved for h5_store metadata.
        """

        _set_user_attrs(self.file[path], attrs)

    def delete(self, path: str) -> None:
        """Delete a group member.

        Parameters
        ----------
        path : str
            Path of the member to remove; intermediate groups are traversed
            read-only.
        """

        parent, name = _parent_group(self.file, path, create=False)
        del parent[name]

    def flush(self) -> None:
        """Flush HDF5 library buffers to disk."""

        self.file.flush()


class AtomicH5Writer:
    """Context manager that atomically replaces a target HDF5 file on success.

    Writes a temporary file in the target directory, optionally fsyncs it,
    validates it as a finalized h5_store, then either ``os.replace``
    (replace=True) or ``os.link`` (replace=False) moves it into place. A
    failure during writing or validation leaves the prior file (if any)
    untouched.

    Parameters
    ----------
    final_path : str or Path
        Destination file path; parent directories are created on entry.
    replace : bool, default=True
        If True, ``os.replace`` overwrites ``final_path`` atomically. If
        False, ``os.link`` creates ``final_path`` and fails if it exists.
    fsync_policy : {"auto", "always", "never"}, default="auto"
        Controls data and directory fsync during the commit. ``"auto"`` keeps
        fsync on regular filesystems and skips it on WSL Windows-drive mounts
        where fsync can block for a long time on large files.

    Attributes
    ----------
    final_path : Path
        Destination file path.
    tmp_path : Path or None
        Temporary file path while the writer is active; ``None`` when closed.

    Side Effects
    ------------
    - Creates and deletes a ``.{name}.*.tmp`` file in the target directory.
    - fsyncs the temporary file and target directory when ``fsync_policy``
      resolves to enabled.
    - Stamps ``_h5store_finalized=True`` before validation.

    Raises
    ------
    OSError
        If the temporary file fails :func:`_validate_h5` (invalid HDF5 or not
        finalized), or if ``os.link`` finds ``final_path`` already present.
    """

    def __init__(
        self,
        final_path: str | Path,
        *,
        replace: bool = True,
        fsync_policy: AtomicFsyncPolicy = "auto",
    ) -> None:
        self.final_path = Path(final_path)
        self._replace = bool(replace)
        self._fsync_policy: AtomicFsyncPolicy = _normalize_fsync_policy(fsync_policy)
        self.tmp_path: Path | None = None
        self._store: H5ReadWriteStore | None = None

    def __enter__(self) -> H5ReadWriteStore:
        """Create the temp file, open it as a mutable store, and return it."""

        self.final_path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(
            prefix=f".{self.final_path.name}.",
            suffix=".tmp",
            dir=self.final_path.parent,
        )
        os.close(fd)
        self.tmp_path = Path(tmp_name)
        self._store = H5ReadWriteStore(self.tmp_path, mode="w").__enter__()
        return self._store

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        """Validate, move into place on success; clean up temp file on failure.

        On exception from the ``with`` body, deletes the temp file and returns.
        On success, finalizes, validates, and atomically moves the file. Any
        failure during validation or the move also deletes the temp file and
        re-raises.
        """

        store = self._store
        tmp_path = self.tmp_path
        if store is None or tmp_path is None:
            return
        try:
            if exc_type is not None:
                store.close()
                tmp_path.unlink(missing_ok=True)
                return
            try:
                store.file.attrs[_ROOT_FINALIZED_ATTR] = True
                store.flush()
                store.close()
                should_fsync = _should_fsync_path(
                    self.final_path.parent, self._fsync_policy
                )
                if should_fsync:
                    _fsync_file(tmp_path)
                _validate_h5(tmp_path)
                if self._replace:
                    os.replace(tmp_path, self.final_path)
                else:
                    os.link(tmp_path, self.final_path)
                    tmp_path.unlink()
                if should_fsync:
                    _fsync_dir(self.final_path.parent)
            except BaseException:
                store.close()
                tmp_path.unlink(missing_ok=True)
                raise
        finally:
            self._store = None
            self.tmp_path = None


def open_h5_readonly(path: str | Path, *, swmr: bool = False) -> H5ReadOnlyStore:
    """Return a read-only store to be used as a context manager.

    Parameters
    ----------
    path : str or Path
        Path to an existing HDF5 file.
    swmr : bool, default=False
        Open in Single-Writer/Multiple-Reader mode.

    Returns
    -------
    H5ReadOnlyStore
        Unentered store; call ``with open_h5_readonly(...) as store:`` to open the file.
    """

    return H5ReadOnlyStore(path, swmr=swmr)


def create_h5_file(path: str | Path) -> H5ReadWriteStore:
    """Return a store that creates a new file, failing if it exists.

    Parameters
    ----------
    path : str or Path
        Target file path; parent directories are created on entry.

    Returns
    -------
    H5ReadWriteStore
        Unentered store in ``"x"`` mode; the partial file is deleted if the
        context exits with an exception.
    """

    return H5ReadWriteStore(path, mode="x")


def open_h5_readwrite(path: str | Path) -> H5ReadWriteStore:
    """Return a store that opens an existing file for in-place updates.

    Parameters
    ----------
    path : str or Path
        Path to an existing HDF5 file.

    Returns
    -------
    H5ReadWriteStore
        Unentered store in ``"r+"`` mode.
    """

    return H5ReadWriteStore(path, mode="r+")


def atomic_replace_h5(
    path: str | Path, *, fsync_policy: AtomicFsyncPolicy = "auto"
) -> AtomicH5Writer:
    """Return an atomic writer that replaces ``path`` on success.

    Parameters
    ----------
    path : str or Path
        Destination file path; overwritten atomically via ``os.replace``.
    fsync_policy : {"auto", "always", "never"}, default="auto"
        Controls file and directory fsync during commit. ``"auto"`` skips
        fsync on WSL Windows-drive mounts that report slow fsync behavior.

    Returns
    -------
    AtomicH5Writer
        Unentered writer; ``with atomic_replace_h5(...) as store:`` writes a temp
        file that replaces the destination only on clean exit.
    """

    return AtomicH5Writer(path, fsync_policy=fsync_policy)


def save_h5_tree(
    path: str | Path,
    payload: Mapping[str, Any],
    *,
    overwrite: bool = False,
    options: DatasetCreationOptions = DatasetCreationOptions(),
    object_policy: ObjectPolicy = "error",
    fsync_policy: AtomicFsyncPolicy = "auto",
) -> Path:
    """Write a payload tree to HDF5.

    If ``overwrite`` is true, the replacement is atomic and leaves the prior
    file untouched if serialization fails. If false, the destination must not
    already exist.

    Parameters
    ----------
    path : str or Path
        Target file path; parent directories are created.
    payload : Mapping[str, Any]
        Nested mapping of arrays, scalars, strings, bytes, None, lists,
        tuples, and sub-mappings.
    overwrite : bool, default=False
        If True, atomically replace an existing file. If False, raise
        ``FileExistsError`` when the file exists.
    options : DatasetCreationOptions, default=DatasetCreationOptions()
        Dataset creation options for leaf datasets.
    object_policy : {"error", "json"}, default="error"
        How to handle values that are not natively supported (arbitrary
        objects). ``"json"`` stores them as JSON strings; ``"error"`` raises.
    fsync_policy : {"auto", "always", "never"}, default="auto"
        Controls file and directory fsync during the temporary-file commit.

    Returns
    -------
    Path
        The written file path.

    Raises
    ------
    FileExistsError
        If ``overwrite`` is False and the file already exists.
    TypeError
        If ``object_policy="error"`` and ``payload`` contains an unsupported
        value type.

    Side Effects
    ------------
    Creates or atomically replaces an HDF5 file on disk.
    """

    path_obj = Path(path)
    if path_obj.exists() and not overwrite:
        raise FileExistsError(path_obj)
    with AtomicH5Writer(
        path_obj, replace=overwrite, fsync_policy=fsync_policy
    ) as store:
        write_h5_tree(
            store, "/", payload, options=options, object_policy=object_policy
        )
    return path_obj


def load_h5_tree(path: str | Path) -> dict[str, Any]:
    """Load a payload tree from HDF5, ignoring metadata attributes.

    Parameters
    ----------
    path : str or Path
        Path to an existing HDF5 file.

    Returns
    -------
    dict[str, Any]
        Nested dictionary mirroring the on-disk group/dataset tree, with
        Python types reconstructed from ``_h5store_kind`` metadata.

    Raises
    ------
    FileNotFoundError
        If ``path`` does not exist.
    """

    with open_h5_readonly(path) as store:
        return read_h5_tree(store, "/")


def write_h5_tree(
    store: H5ReadWriteStore,
    path: str,
    payload: Mapping[str, Any],
    *,
    options: DatasetCreationOptions = DatasetCreationOptions(),
    object_policy: ObjectPolicy = "error",
) -> None:
    """Write a nested mapping as HDF5 groups and datasets.

    Parameters
    ----------
    store : H5ReadWriteStore
        Open mutable store (entered as a context manager).
    path : str
        Group path under which to write the payload; ``"/"`` writes at root.
    payload : Mapping[str, Any]
        Nested mapping of arrays, scalars, strings, bytes, None, lists,
        tuples, and sub-mappings.
    options : DatasetCreationOptions, default=DatasetCreationOptions()
        Dataset creation options for leaf datasets.
    object_policy : {"error", "json"}, default="error"
        How to handle unsupported value types (see :func:`save_h5_tree`).

    Raises
    ------
    TypeError
        If ``object_policy="error"`` and ``payload`` contains an unsupported
        value type.
    ValueError
        If a payload key is empty, contains ``/``, or equals ``"."`` / ``".."``.
    """

    group = store.require_group(path) if path not in ("", "/") else store.file
    for key, value in payload.items():
        _write_value(
            group,
            _validate_child_name(key),
            value,
            options=options,
            object_policy=object_policy,
        )


def read_h5_tree(store: H5ReadOnlyStore, path: str = "/") -> dict[str, Any]:
    """Read a group payload into a nested dictionary, ignoring attributes.

    Parameters
    ----------
    store : H5ReadOnlyStore
        Open read-only store (entered as a context manager).
    path : str, default="/"
        Group path to read; ``"/"`` reads the whole tree.

    Returns
    -------
    dict[str, Any]
        Nested dictionary with Python types reconstructed from kind metadata.

    Raises
    ------
    TypeError
        If a node is neither a group nor a dataset.
    """

    group = store.get_group(path)
    return {str(name): _read_node(group[name]) for name in group.keys()}


def _to_numpy_value(
    value: Any, *, dtype: np.dtype | type[np.generic] | None = None
) -> np.ndarray:
    """Convert a tensor-like or array-like value to a NumPy array.

    Detaches, moves to CPU, and converts PyTorch tensors via duck-typing of
    ``detach()`` / ``cpu()`` / ``numpy()`` so this module does not import
    PyTorch.

    Parameters
    ----------
    value : Any
        torch.Tensor, np.ndarray, or any value accepted by ``np.asarray``.
    dtype : np.dtype or type[np.generic] or None, default=None
        Target dtype. ``None`` preserves the source dtype.

    Returns
    -------
    np.ndarray
        NumPy array view of the input (zero-copy when possible).
    """

    array_like = value
    if hasattr(array_like, "detach"):
        array_like = array_like.detach()
    if hasattr(array_like, "cpu"):
        array_like = array_like.cpu()
    if hasattr(array_like, "numpy"):
        array = array_like.numpy()
    else:
        array = np.asarray(array_like)
    if dtype is not None:
        array = array.astype(dtype, copy=False)
    return array


def _write_value(
    group: h5py.Group | h5py.File,
    key: str,
    value: Any,
    *,
    options: DatasetCreationOptions,
    object_policy: ObjectPolicy,
) -> None:
    """Write one payload entry as a subgroup or typed dataset.

    Mappings become nested groups; every other value is dispatched through
    :func:`_prepare_dataset_value` and stored as a dataset tagged with kind
    metadata. An existing entry at ``key`` is replaced.
    """
    if isinstance(value, Mapping):
        if key in group:
            del group[key]
        subgroup = group.create_group(key, track_order=True)
        for sub_key, sub_value in value.items():
            _write_value(
                subgroup,
                _validate_child_name(sub_key),
                sub_value,
                options=options,
                object_policy=object_policy,
            )
        return

    if key in group:
        del group[key]
    data, dtype, metadata = _prepare_dataset_value(
        value, object_policy=object_policy
    )
    kwargs = _dataset_kwargs(options, data=data, shape=None)
    dataset = group.create_dataset(key, data=data, dtype=dtype, **kwargs)
    for attr_key, attr_value in metadata.items():
        dataset.attrs[attr_key] = attr_value


def _read_node(node: h5py.HLObject) -> Any:
    """Reconstruct one payload node into a nested dict or scalar value.

    Groups recurse into sub-dicts; datasets are decoded by
    :func:`_read_dataset_value`; any other node type raises.
    """
    if isinstance(node, h5py.Group):
        return {str(name): _read_node(node[name]) for name in node.keys()}
    if not isinstance(node, h5py.Dataset):
        raise TypeError(f"Unexpected HDF5 node type: {type(node).__name__}")
    return _read_dataset_value(node)


def _prepare_dataset_value(
    value: Any, *, object_policy: ObjectPolicy
) -> tuple[Any, Any | None, dict[str, str]]:
    """Map a Python value to ``(data, dtype, kind_metadata)`` for storage.

    Tags each value with ``_h5store_kind`` (storage layout) and
    ``_h5store_python_type`` (original Python type) so :func:`_read_dataset_value`
    can reconstruct the exact Python type. Numpy arrays/scalars, strings,
    bytes blobs, numerics, lists/tuples, ``None``, and (with
    ``object_policy="json"``) arbitrary objects are supported.
    """
    metadata: dict[str, str] = {}

    if value is None:
        metadata[_KIND_ATTR] = _KIND_NONE
        metadata[_PY_TYPE_ATTR] = _PY_NONE
        return np.array(0, dtype=np.uint8), None, metadata

    if hasattr(value, "detach"):
        value = _to_numpy_value(value)

    if isinstance(value, np.ndarray):
        metadata[_PY_TYPE_ATTR] = _PY_NDARRAY
        return _prepare_array_value(value, metadata)

    if isinstance(value, np.generic):
        if isinstance(value, np.str_):
            metadata[_KIND_ATTR] = _KIND_STR
            metadata[_PY_TYPE_ATTR] = _PY_NUMPY_SCALAR
            return str(value), h5py.string_dtype(encoding="utf-8"), metadata
        if isinstance(value, np.bytes_):
            metadata[_KIND_ATTR] = _KIND_BYTES
            metadata[_PY_TYPE_ATTR] = _PY_NUMPY_SCALAR
            return value, None, metadata
        metadata[_KIND_ATTR] = _KIND_ARRAY
        metadata[_PY_TYPE_ATTR] = _PY_NUMPY_SCALAR
        return value, None, metadata

    if isinstance(value, str):
        metadata[_KIND_ATTR] = _KIND_STR
        metadata[_PY_TYPE_ATTR] = _PY_SCALAR
        return value, h5py.string_dtype(encoding="utf-8"), metadata

    if isinstance(value, bytes):
        metadata[_KIND_ATTR] = _KIND_BYTES_BLOB
        metadata[_PY_TYPE_ATTR] = _PY_SCALAR
        return np.void(value), None, metadata

    if isinstance(value, (bool, int, float, complex)):
        metadata[_KIND_ATTR] = _KIND_ARRAY
        metadata[_PY_TYPE_ATTR] = _PY_SCALAR
        return value, None, metadata

    if isinstance(value, (list, tuple)):
        metadata[_PY_TYPE_ATTR] = _PY_LIST if isinstance(value, list) else _PY_TUPLE
        try:
            array = np.asarray(value)
        except ValueError:
            return _prepare_json_value(value, metadata, object_policy=object_policy)
        if array.dtype.kind == "O" and not _object_array_is_supported_string_array(
            array
        ):
            return _prepare_json_value(value, metadata, object_policy=object_policy)
        return _prepare_array_value(array, metadata)

    return _prepare_json_value(value, metadata, object_policy=object_policy)


def _prepare_array_value(
    array: np.ndarray, metadata: dict[str, str]
) -> tuple[Any, Any | None, dict[str, str]]:
    """Pick the storage kind and dtype for an ndarray payload.

    Unicode (``U``) and object-str arrays are stored as UTF-8 variable-length
    strings; bytes (``S``) and object-bytes arrays are stored as ASCII or raw
    bytes. Mixed object arrays raise.
    """
    if array.dtype.kind == "U":
        metadata[_KIND_ATTR] = _KIND_STR
        return (array.astype(object), h5py.string_dtype(encoding="utf-8"), metadata)
    if array.dtype.kind == "S":
        metadata[_KIND_ATTR] = _KIND_BYTES
        return array, None, metadata
    if array.dtype.kind == "O":
        if _object_array_all_of(array, str):
            metadata[_KIND_ATTR] = _KIND_STR
            return (
                array.astype(object),
                h5py.string_dtype(encoding="utf-8"),
                metadata,
            )
        if _object_array_all_of(array, bytes):
            metadata[_KIND_ATTR] = _KIND_BYTES
            return (
                array.astype(object),
                h5py.string_dtype(encoding="ascii"),
                metadata,
            )
        raise TypeError(
            "object dtype arrays are only supported when every element is str or bytes"
        )
    metadata[_KIND_ATTR] = _KIND_ARRAY
    return array, None, metadata


def _prepare_json_value(
    value: Any, metadata: dict[str, str], *, object_policy: ObjectPolicy
) -> tuple[Any, Any, dict[str, str]]:
    """Serialize an unsupported value as a JSON string, or raise.

    Parameters
    ----------
    value : Any
        Value not handled by :func:`_prepare_dataset_value`.
    metadata : dict[str, str]
        Kind metadata dict, mutated in place.
    object_policy : {"error", "json"}
        ``"json"`` stores the value as a UTF-8 JSON string; ``"error"`` raises.

    Raises
    ------
    TypeError
        If ``object_policy="error"``.
    """
    if object_policy != "json":
        raise TypeError(
            f"Unsupported HDF5 payload value of type {type(value).__name__}; "
            "pass object_policy='json' to store it as JSON"
        )
    metadata[_KIND_ATTR] = _KIND_JSON
    metadata[_PY_TYPE_ATTR] = _KIND_JSON
    return json.dumps(value), h5py.string_dtype(encoding="utf-8"), metadata


def _read_dataset_value(dataset: h5py.Dataset) -> Any:
    """Reconstruct the original Python value from a dataset and its kind tag.

    Uses ``_h5store_kind`` to pick the read view (raw, ``asstr()``, JSON) and
    ``_h5store_python_type`` to restore list/tuple/scalar/ndarray typing.
    """
    kind = _decode_attr(dataset.attrs.get(_KIND_ATTR, _KIND_ARRAY))
    py_type = _decode_attr(dataset.attrs.get(_PY_TYPE_ATTR, _PY_NDARRAY))

    if kind == _KIND_NONE:
        return None
    if kind == _KIND_JSON:
        return json.loads(str(dataset.asstr()[()]))
    if kind == _KIND_STR:
        raw = dataset.asstr()[()]
    elif kind == _KIND_BYTES_BLOB:
        raw = dataset[()]
        return raw.tobytes() if hasattr(raw, "tobytes") else bytes(raw)
    else:
        raw = dataset[()]

    if py_type == _PY_LIST:
        return (
            raw.tolist() if isinstance(raw, np.ndarray) else [_to_native_scalar(raw)]
        )
    if py_type == _PY_TUPLE:
        values = (
            raw.tolist() if isinstance(raw, np.ndarray) else [_to_native_scalar(raw)]
        )
        return tuple(values)
    if py_type == _PY_NDARRAY:
        if kind == _KIND_STR:
            return np.asarray(raw, dtype=str)
        return np.asarray(raw)
    if py_type in (_PY_SCALAR, _PY_NUMPY_SCALAR):
        return _to_native_scalar(raw)
    return raw


def _dataset_kwargs(
    options: DatasetCreationOptions, *, data: Any, shape: tuple[int, ...] | None
) -> dict[str, Any]:
    """Build ``create_dataset`` kwargs from non-None ``DatasetCreationOptions`` fields.

    Returns an empty dict for scalar payloads (``shape == ()``), since HDF5
    forbids chunking/filters on scalar datasets.
    """
    inferred_shape = tuple(shape) if shape is not None else np.shape(data)
    if inferred_shape == ():
        return {}

    kwargs: dict[str, Any] = {}
    if options.chunks is not None:
        kwargs["chunks"] = options.chunks
    if options.maxshape is not None:
        kwargs["maxshape"] = options.maxshape
    if options.compression is not None:
        kwargs["compression"] = options.compression
        if options.compression_opts is not None:
            kwargs["compression_opts"] = options.compression_opts
    if options.shuffle:
        kwargs["shuffle"] = True
    if options.fletcher32:
        kwargs["fletcher32"] = True
    if options.fillvalue is not None:
        kwargs["fillvalue"] = options.fillvalue
    if options.rdcc_nbytes is not None:
        kwargs["rdcc_nbytes"] = options.rdcc_nbytes
    if options.rdcc_nslots is not None:
        kwargs["rdcc_nslots"] = options.rdcc_nslots
    if options.rdcc_w0 is not None:
        kwargs["rdcc_w0"] = options.rdcc_w0
    return kwargs


def _set_user_attrs(node: h5py.HLObject, attrs: Mapping[str, Any]) -> None:
    """Write user metadata attributes, rejecting reserved ``_h5store_`` keys.

    Raises
    ------
    ValueError
        If any key starts with ``_h5store_``.
    """
    for key, value in attrs.items():
        key = str(key)
        if key.startswith("_h5store_"):
            raise ValueError(f"{key!r} is reserved for h5_store metadata")
        node.attrs[key] = value


def _parent_group(
    root: h5py.File, path: str, *, create: bool
) -> tuple[h5py.Group | h5py.File, str]:
    """Resolve the parent group and leaf name for a slash-separated ``path``.

    When ``create`` is True, missing intermediate groups are created; when
    False, they are traversed read-only.
    """
    parents, name = _split_dataset_path(path)
    group: h5py.Group | h5py.File = root
    for part in parents:
        next_node = group.require_group(part) if create else group[part]
        if not isinstance(next_node, h5py.Group):
            raise TypeError(f"Parent path component {part!r} is not a group")
        group = next_node
    return group, name


def _split_dataset_path(path: str) -> tuple[list[str], str]:
    """Split a dataset path into (parent_parts, leaf_name); root is invalid."""
    parts = _split_group_path(path)
    if not parts:
        raise ValueError("Dataset path must not be empty or root")
    return parts[:-1], parts[-1]


def _split_group_path(path: str) -> list[str]:
    """Split a group path into non-empty parts, rejecting ``.`` / ``..``."""
    path = str(path)
    if path in ("", "/"):
        return []
    parts = [part for part in path.strip("/").split("/") if part]
    if any(part in (".", "..") for part in parts):
        raise ValueError(f"Invalid HDF5 path: {path!r}")
    return parts


def _validate_child_name(key: Any) -> str:
    """Validate that a payload key is a single non-empty path component."""
    name = str(key)
    if name == "" or "/" in name:
        raise ValueError(
            f"Payload keys must be non-empty single HDF5 path components: {name!r}"
        )
    if name in (".", ".."):
        raise ValueError(f"Invalid payload key: {name!r}")
    return name


def _normalize_axis(axis: int, ndim: int) -> int:
    """Normalize a possibly-negative axis and bounds-check it."""
    if axis < 0:
        axis += ndim
    if axis < 0 or axis >= ndim:
        raise ValueError(f"axis {axis} is out of bounds for rank {ndim}")
    return axis


def _object_array_is_supported_string_array(array: np.ndarray) -> bool:
    """Return True if an object array holds only str or only bytes."""
    return _object_array_all_of(array, str) or _object_array_all_of(array, bytes)


def _object_array_all_of(array: np.ndarray, typ: type) -> bool:
    """Return True if every element of ``array`` is an instance of ``typ``."""
    return all(isinstance(item, typ) for item in array.ravel().tolist())


def _to_native_scalar(value: Any) -> Any:
    """Convert 0-D arrays and numpy scalars to native Python scalars."""
    if isinstance(value, np.ndarray) and value.shape == ():
        return _to_native_scalar(value[()])
    if isinstance(value, np.generic):
        return value.item()
    return value


def _decode_attr(value: Any) -> Any:
    """Decode an HDF5 attribute value to a native Python value."""
    if isinstance(value, bytes):
        return value.decode("utf-8")
    if isinstance(value, np.bytes_):
        return bytes(value).decode("utf-8")
    if isinstance(value, np.generic):
        return value.item()
    return value


def _normalize_fsync_policy(fsync_policy: AtomicFsyncPolicy) -> AtomicFsyncPolicy:
    """Return a validated fsync policy."""

    if fsync_policy not in _FSYNC_POLICIES:
        raise ValueError(
            f"fsync_policy must be one of {_FSYNC_POLICIES}, got {fsync_policy!r}"
        )
    return fsync_policy


def _should_fsync_path(path: Path, fsync_policy: AtomicFsyncPolicy) -> bool:
    """Return whether atomic commit should fsync on ``path``."""

    if fsync_policy == "always":
        return True
    if fsync_policy == "never":
        return False
    fs_type = _filesystem_type_for_path(path)
    return fs_type not in _SLOW_FSYNC_FS_TYPES


def _filesystem_type_for_path(path: Path) -> str | None:
    """Return the Linux mount filesystem type that contains ``path``."""

    try:
        mountinfo_lines = _LINUX_MOUNTINFO_PATH.read_text(
            encoding="utf-8"
        ).splitlines()
    except OSError:
        return None

    target_path = path.resolve(strict=False)
    best_mount_len = -1
    best_fs_type: str | None = None
    for line in mountinfo_lines:
        fields = line.split()
        try:
            separator_index = fields.index("-")
        except ValueError:
            continue
        if separator_index < 5 or separator_index + 1 >= len(fields):
            continue
        mount_path = Path(_decode_mountinfo_field(fields[4])).resolve(strict=False)
        if not target_path.is_relative_to(mount_path):
            continue
        mount_len = len(str(mount_path))
        if mount_len > best_mount_len:
            best_mount_len = mount_len
            best_fs_type = fields[separator_index + 1]
    return best_fs_type


def _decode_mountinfo_field(value: str) -> str:
    """Decode octal escapes used by Linux mountinfo fields."""

    for escaped, decoded in _MOUNTINFO_ESCAPES.items():
        value = value.replace(escaped, decoded)
    return value


def _validate_h5(path: Path) -> None:
    """Verify ``path`` is a valid, finalized h5_store.

    Raises
    ------
    OSError
        If the file is not valid HDF5 or was not finalized cleanly.
    """
    if not h5py.is_hdf5(path):
        raise OSError(f"Not a valid HDF5 file: {path}")
    # 仅这次只读校验禁用 HDF5 POSIX 文件锁：此处的 path 是 atomic_replace_h5
    # 创建的唯一命名临时文件，写句柄已成功关闭，校验阶段不存在合法并发写入者。
    # 在 WSL2 9p 文件系统（/mnt/d）上锁释放是异步的，close 后立即重开取锁会命中
    # EAGAIN -> BlockingIOError [Errno 11]；locking=False 仅影响本次打开，不改其它路径。
    with h5py.File(path, "r", locking=False) as file:
        finalized = bool(file.attrs.get(_ROOT_FINALIZED_ATTR, False))
    if not finalized:
        raise OSError(f"HDF5 store was not finalized: {path}")


def _fsync_file(path: Path) -> None:
    """fsync a file's data so atomic replacement survives a crash."""
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _fsync_dir(path: Path) -> None:
    """fsync a directory so the rename/link is durable."""
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
