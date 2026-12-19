"""Bounded archive decompression helpers for SPOF-Bench (stdlib-only).

Protects CLI loaders (`spof-bench-verify`, `spof-bench-privacy-check`, and
`scripts/ingest_submission.py`) against decompression bombs in untrusted
`.json.gz` and `.eval` zip archives by enforcing:
  - Per-entry and cumulative decompressed byte limits on actual bytes read
    (never trusting spoofable `ZipInfo.file_size` headers alone).
  - Zip entry-count and declared-size pre-checks before reading entries or
    delegating to third-party readers such as `inspect_ai.log.read_eval_log`.
"""

from __future__ import annotations

import gzip
import zipfile
from pathlib import Path

DEFAULT_MAX_DECOMPRESSED_BYTES = 100 * 1024 * 1024  # 100 MiB cumulative
DEFAULT_MAX_ZIP_ENTRY_BYTES = 64 * 1024 * 1024  # 64 MiB per zip entry
DEFAULT_MAX_ZIP_ENTRIES = 10_000
DEFAULT_READ_CHUNK_BYTES = 64 * 1024  # 64 KiB read chunks


def _validate_positive_int(name: str, value: int) -> None:
    if value <= 0:
        raise ValueError(f"{name} must be positive, got {value}")


def read_gzip_text_bounded(
    path: str | Path,
    max_bytes: int = DEFAULT_MAX_DECOMPRESSED_BYTES,
    *,
    chunk_size: int = DEFAULT_READ_CHUNK_BYTES,
    encoding: str = "utf-8",
) -> str:
    """Read and decode a gzip file in fixed chunks, aborting if bytes exceed `max_bytes`."""
    _validate_positive_int("max_bytes", max_bytes)
    _validate_positive_int("chunk_size", chunk_size)

    file_path = Path(path)
    chunks: list[bytes] = []
    total = 0

    with gzip.open(file_path, "rb") as fh:
        while True:
            to_read = min(chunk_size, max_bytes - total + 1)
            chunk = fh.read(to_read)
            if not chunk:
                break
            total += len(chunk)
            if total > max_bytes:
                raise ValueError(
                    f"Decompressed gzip archive {file_path} exceeds maximum allowed "
                    f"size of {max_bytes} bytes"
                )
            chunks.append(chunk)

    return b"".join(chunks).decode(encoding)


def validate_zip_archive_limits(
    zf: zipfile.ZipFile,
    *,
    archive_path: str | Path | None = None,
    max_entries: int = DEFAULT_MAX_ZIP_ENTRIES,
    max_entry_bytes: int = DEFAULT_MAX_ZIP_ENTRY_BYTES,
    max_total_bytes: int = DEFAULT_MAX_DECOMPRESSED_BYTES,
) -> list[zipfile.ZipInfo]:
    """Validate zip entry count and declared `ZipInfo.file_size` limits before reading."""
    _validate_positive_int("max_entries", max_entries)
    _validate_positive_int("max_entry_bytes", max_entry_bytes)
    _validate_positive_int("max_total_bytes", max_total_bytes)

    label = str(archive_path or zf.filename or "<zip>")
    infos = zf.infolist()

    if len(infos) > max_entries:
        raise ValueError(
            f"Zip archive {label} contains {len(infos)} entries, exceeding maximum "
            f"allowed count of {max_entries}"
        )

    declared_total = 0
    seen_names: set[str] = set()
    for info in infos:
        if info.filename in seen_names:
            raise ValueError(
                f"Zip archive {label} contains duplicate entry name {info.filename!r}"
            )
        seen_names.add(info.filename)
        entry_size = max(0, int(info.file_size))
        if entry_size > max_entry_bytes:
            raise ValueError(
                f"Zip entry {info.filename!r} in {label} declares {entry_size} bytes, "
                f"exceeding maximum allowed per-entry size of {max_entry_bytes} bytes"
            )
        declared_total += entry_size
        if declared_total > max_total_bytes:
            raise ValueError(
                f"Zip archive {label} declares at least {declared_total} decompressed "
                f"bytes across entries, exceeding maximum allowed cumulative size of "
                f"{max_total_bytes} bytes"
            )

    return infos


def validate_zip_file_limits(
    path: str | Path,
    *,
    max_entries: int = DEFAULT_MAX_ZIP_ENTRIES,
    max_entry_bytes: int = DEFAULT_MAX_ZIP_ENTRY_BYTES,
    max_total_bytes: int = DEFAULT_MAX_DECOMPRESSED_BYTES,
) -> list[zipfile.ZipInfo]:
    """Open a zip archive and validate entry count and declared size limits."""
    file_path = Path(path)
    with zipfile.ZipFile(file_path, "r") as zf:
        return validate_zip_archive_limits(
            zf,
            archive_path=file_path,
            max_entries=max_entries,
            max_entry_bytes=max_entry_bytes,
            max_total_bytes=max_total_bytes,
        )


def read_zip_entry_bytes_bounded(
    zf: zipfile.ZipFile,
    info: zipfile.ZipInfo,
    *,
    archive_path: str | Path | None = None,
    max_entry_bytes: int = DEFAULT_MAX_ZIP_ENTRY_BYTES,
    remaining_total_bytes: int = DEFAULT_MAX_DECOMPRESSED_BYTES,
    chunk_size: int = DEFAULT_READ_CHUNK_BYTES,
) -> bytes:
    """Read a zip entry in chunks, enforcing both per-entry and cumulative byte caps."""
    _validate_positive_int("max_entry_bytes", max_entry_bytes)
    _validate_positive_int("chunk_size", chunk_size)
    if remaining_total_bytes < 0:
        raise ValueError(
            f"remaining_total_bytes must be non-negative, got {remaining_total_bytes}"
        )

    label = str(archive_path or zf.filename or "<zip>")
    declared_size = max(0, int(info.file_size))
    if declared_size > max_entry_bytes:
        raise ValueError(
            f"Zip entry {info.filename!r} in {label} declares {declared_size} bytes, "
            f"exceeding maximum allowed per-entry size of {max_entry_bytes} bytes"
        )
    if declared_size > remaining_total_bytes:
        raise ValueError(
            f"Zip entry {info.filename!r} in {label} declares {declared_size} bytes, "
            f"exceeding remaining cumulative decompressed size budget of "
            f"{remaining_total_bytes} bytes"
        )

    effective_limit = min(max_entry_bytes, remaining_total_bytes)
    chunks: list[bytes] = []
    entry_total = 0

    with zf.open(info, "r") as fh:
        while True:
            to_read = min(chunk_size, effective_limit - entry_total + 1)
            chunk = fh.read(to_read)
            if not chunk:
                break
            entry_total += len(chunk)
            if entry_total > max_entry_bytes:
                raise ValueError(
                    f"Decompressed zip entry {info.filename!r} in {label} exceeds "
                    f"maximum allowed per-entry size of {max_entry_bytes} bytes"
                )
            if entry_total > remaining_total_bytes:
                raise ValueError(
                    f"Decompressed zip archive {label} exceeds maximum allowed "
                    f"cumulative size while reading {info.filename!r}"
                )
            chunks.append(chunk)

    return b"".join(chunks)


def read_zip_entry_text_bounded(
    zf: zipfile.ZipFile,
    info: zipfile.ZipInfo,
    *,
    archive_path: str | Path | None = None,
    max_entry_bytes: int = DEFAULT_MAX_ZIP_ENTRY_BYTES,
    remaining_total_bytes: int = DEFAULT_MAX_DECOMPRESSED_BYTES,
    chunk_size: int = DEFAULT_READ_CHUNK_BYTES,
    encoding: str = "utf-8",
) -> tuple[str, int]:
    """Read and decode a zip entry with bounded decompression, returning `(text, n_bytes)`."""
    raw = read_zip_entry_bytes_bounded(
        zf,
        info,
        archive_path=archive_path,
        max_entry_bytes=max_entry_bytes,
        remaining_total_bytes=remaining_total_bytes,
        chunk_size=chunk_size,
    )
    return raw.decode(encoding), len(raw)
