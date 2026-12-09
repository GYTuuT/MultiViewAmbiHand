"""Recover a leading rig group from ZIP local records without a central directory.

The 261115 archive starts with a contiguous fruit/ tree. Only acquisition files
are extracted; the existing rig builder owns image quality and group construction.
"""

import os
import sys

sys.path.insert(0, os.getcwd())

import csv
import json
import logging
import mmap
import re
import struct
import zlib
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO
from zipfile import BadZipFile

from data.CustomMultiview.prepare_rig_system import prepare_group
from ProjectPathManager import PROJECT_PATH_MANAGER

__all__ = ["recover_rig_group"]

_LOG = logging.getLogger(__name__)
_HEADER = struct.Struct("<4s5H3I2H")
_DESCRIPTOR = struct.Struct("<4s3I")


def _read_payload(
    data: mmap.mmap,
    start: int,
    method: int,
    compressed_size: int | None,
    output: BinaryIO | None,
) -> tuple[int, int, int]:
    """Use the Deflate end marker, rather than byte signatures, as the boundary."""
    cursor, checksum, size = start, 0, 0
    decoder = zlib.decompressobj(-15) if method == 8 else None
    end = len(data) if compressed_size is None else start + compressed_size
    while cursor < end:
        chunk = data[cursor : min(cursor + 65536, end)]
        if not chunk:
            raise BadZipFile(f"Truncated payload at archive offset {cursor}")
        cursor += len(chunk)
        content = chunk if decoder is None else decoder.decompress(chunk)
        checksum = zlib.crc32(content, checksum)
        size += len(content)
        if output is not None:
            output.write(content)
        if decoder is not None and decoder.eof:
            cursor -= len(decoder.unused_data)
            break
    if decoder is not None and not decoder.eof:
        raise BadZipFile(f"Truncated Deflate stream at archive offset {start}")
    return cursor, checksum, size


def recover_rig_group(archive: Path, destination: Path) -> dict[str, Any]:
    """Extract and CRC-check the leading contiguous rig group into a new directory.

    Local headers and Deflate end markers allow recovery when the ZIP central
    directory is lost. The destination basename selects the leading group.
    Extraction stops at the first other topic, before reading its payload.

    Parameters
    ----------
    archive : Path
        ZIP containing the selected group first, as in 261115.zip.
    destination : Path
        New recovery directory, e.g. CustomData_recovery/261115/fruit.

    Returns
    -------
    dict[str, Any]
        Recovery byte range, CRC coverage, extracted counts and excluded members.

    Raises
    ------
    BadZipFile
        If a selected group's stream, CRC, size or image/index correspondence fails.
    NotImplementedError
        If the group uses encryption, ZIP64 sizes or an unsupported ZIP encoding.

    Side Effects
    ------------
    Writes acquisition JPEGs, meta.json, calib.json, index.csv and a recovery
    report. Refuses an existing destination and retains partial output on failure.
    The archive remains unchanged.

    Notes
    -----
    Supports stored and Deflate members, including signed 32-bit Deflate data
    descriptors. A non-leading group or a different ZIP encoding requires
    extending this recovery boundary before processing that new input.
    """
    destination.mkdir(parents=True, exist_ok=False)
    prefix = destination.name + "/"
    metadata_names = {"meta.json", "calib.json", "index.csv"}
    images: set[str] = set()
    excluded = []
    offset = member_count = extracted_bytes = extracted_count = 0
    next_topic = None
    with (
        archive.open("rb") as handle,
        mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ) as data,
    ):
        while True:
            (
                signature,
                _,
                flags,
                method,
                _,
                _,
                checksum,
                compressed_size,
                size,
                name_size,
                extra_size,
            ) = _HEADER.unpack_from(data, offset)
            if signature != b"PK\x03\x04":
                raise BadZipFile(f"Missing local header at offset {offset}")
            name_start = offset + _HEADER.size
            name = data[name_start : name_start + name_size].decode(
                "utf-8" if flags & 0x800 else "cp437"
            )
            if not name.startswith(prefix):
                next_topic = name
                break
            relative = name[len(prefix) :]
            if flags & ~0x808 or method not in (0, 8):
                raise NotImplementedError(f"Unsupported ZIP encoding: {name}")
            if 0xFFFFFFFF in (compressed_size, size):
                raise NotImplementedError(f"ZIP64 member: {name}")
            descriptor = bool(flags & 8)
            if descriptor and method != 8:
                raise NotImplementedError(f"Stored data descriptor: {name}")
            is_image = re.fullmatch(r"cam[0-7]/[0-9]{6}\.jpg", relative)
            selected = bool(is_image) or relative in metadata_names
            target = destination / relative
            if selected:
                target.parent.mkdir(parents=True, exist_ok=True)
            payload_start = name_start + name_size + extra_size
            context = target.open("xb") if selected else nullcontext(None)
            with context as output:
                try:
                    payload_end, actual_crc, actual_size = _read_payload(
                        data,
                        payload_start,
                        method,
                        None if descriptor else compressed_size,
                        output,
                    )
                except zlib.error as error:
                    raise BadZipFile(f"Invalid Deflate payload: {name}") from error
            if descriptor:
                marker, checksum, compressed_size, size = _DESCRIPTOR.unpack_from(
                    data, payload_end
                )
                if marker != b"PK\x07\x08":
                    raise BadZipFile(f"Missing signed data descriptor: {name}")
            if (
                actual_crc != checksum
                or actual_size != size
                or payload_end - payload_start != compressed_size
            ):
                raise BadZipFile(f"CRC or payload size mismatch: {name}")
            offset = payload_end + (_DESCRIPTOR.size if descriptor else 0)
            member_count += 1
            if selected:
                extracted_count += 1
                extracted_bytes += actual_size
                if is_image:
                    images.add(relative)
            elif not name.endswith("/"):
                excluded.append(name)
            if member_count % 10000 == 0:
                _LOG.info(
                    "CRC-checked %d members; extracted %.2f GiB",
                    member_count,
                    extracted_bytes / 1024**3,
                )
    with (destination / "index.csv").open(newline="") as handle:
        indexed_images = {row["path"] for row in csv.DictReader(handle)}
    if images != indexed_images:
        raise BadZipFile("Recovered JPEG members differ from index.csv paths")
    for name in metadata_names:
        json_or_csv = destination / name
        if name.endswith(".json"):
            json.loads(json_or_csv.read_text())
    report = {
        "archive": str(archive.absolute()),
        "group": destination.name,
        "archive_start_offset": 0,
        "archive_end_offset": offset,
        "next_topic": next_topic,
        "crc_checked_members": member_count,
        "all_member_crcs_verified": True,
        "extracted_files": extracted_count,
        "extracted_bytes": extracted_bytes,
        "images": len(images),
        "image_index_paths_match": True,
        "excluded_members": excluded,
    }
    (destination / "recovery_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    )
    return report


@dataclass
class RunConfig:
    """Select the damaged archive, recovery copy and unpublished candidate.

    Attributes
    ----------
    archive : Path
        Original archive, opened read-only.
    recovery : Path
        New directory whose basename selects the leading group.
    destination : Path
        New rig candidate. Publication follows validation as a separate operation.
    """

    archive: Path = Path("/mnt/c/Users/gyting/Desktop/261115.zip")
    recovery: Path = (
        PROJECT_PATH_MANAGER.data_root / "CustomData_recovery/261115/fruit"
    )
    destination: Path = (
        PROJECT_PATH_MANAGER.data_root
        / "CustomData_build/rig_system_8_views/groups/fruit"
    )


def main(config: RunConfig) -> None:
    """Recover acquisition files and build a fully image-checked candidate.

    Parameters
    ----------
    config : RunConfig
        Archive and new output paths for this recovery.

    Side Effects
    ------------
    Writes the recovery tree and candidate, using the rig builder's two CPU
    workers. Copies the recovery report into the candidate without publishing it.
    """
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    recover_rig_group(config.archive, config.recovery)
    report = prepare_group(config.recovery, config.destination)
    with (config.destination / "recovery_report.json").open("xb") as handle:
        handle.write((config.recovery / "recovery_report.json").read_bytes())
    _LOG.info("Validated %d images at %s", report["images"], config.destination)


if __name__ == "__main__":
    main(RunConfig())
