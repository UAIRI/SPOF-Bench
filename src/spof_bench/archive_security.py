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
import importlib
import io
import struct
import zipfile
import zlib
from pathlib import Path
from typing import Any

DEFAULT_MAX_DECOMPRESSED_BYTES = 100 * 1024 * 1024  # 100 MiB cumulative
DEFAULT_MAX_ZIP_ENTRY_BYTES = 64 * 1024 * 1024  # 64 MiB per zip entry
DEFAULT_MAX_ZIP_ENTRIES = 10_000
DEFAULT_READ_CHUNK_BYTES = 64 * 1024  # 64 KiB read chunks
ZIP_ZSTANDARD: int = int(getattr(zipfile, "ZIP_ZSTANDARD", 93))

_ZIP_LOCAL_HEADER_STRUCT = struct.Struct("<4sHHHHHIIIHH")
_ZIP_LOCAL_HEADER_SIGNATURE = b"PK\x03\x04"
_ZSTD_BACKEND_MODULES: tuple[str, ...] = (
    "compression.zstd",
    "zstandard",
    "pyzstd",
    "backports.zstd",
)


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


class _BoundedFileSlice(io.RawIOBase):
    """Read-only slice over a fixed byte span of an open binary stream."""

    def __init__(self, fp: Any, length: int) -> None:
        self._fp = fp
        self._remaining = max(0, int(length))

    @property
    def remaining(self) -> int:
        return self._remaining

    def readable(self) -> bool:
        return True

    def read(self, size: int = -1) -> bytes:
        if self._remaining <= 0:
            return b""
        to_read = (
            self._remaining if size is None or size < 0 else min(size, self._remaining)
        )
        if to_read <= 0:
            return b""
        data = self._fp.read(to_read)
        if not data:
            self._remaining = 0
            return b""
        self._remaining -= len(data)
        return bytes(data)

    def readinto(self, b: Any) -> int:
        data = self.read(len(b))
        n = len(data)
        b[:n] = data
        return n


def _load_zstd_backend() -> tuple[str, Any] | None:
    """Return the first available streaming ZSTD module, or `None` if unavailable."""
    for mod_name in _ZSTD_BACKEND_MODULES:
        try:
            mod = importlib.import_module(mod_name)
        except Exception:
            continue
        if hasattr(mod, "ZstdDecompressor"):
            return mod_name, mod
    return None


def _decompress_zstd_slice_bounded(
    raw_slice: _BoundedFileSlice,
    *,
    entry_name: str,
    label: str,
    max_entry_bytes: int,
    remaining_total_bytes: int,
    chunk_size: int,
) -> bytes:
    """Stream-decompress a ZSTD byte slice with strict per-entry and cumulative output caps."""
    backend = _load_zstd_backend()
    if backend is None:
        raise ValueError(
            f"Cannot safely decompress ZSTD zip entry {entry_name!r} in {label}: "
            "no bounded streaming ZSTD decoder is available "
            "(requires Python 3.14+ compression.zstd, zstandard, pyzstd, or backports.zstd; "
            "refusing unbounded fallback)."
        )

    _, mod = backend
    effective_limit = min(max_entry_bytes, remaining_total_bytes)
    chunks: list[bytes] = []
    entry_total = 0

    def _record_chunk(out: bytes) -> None:
        nonlocal entry_total
        if not out:
            return
        entry_total += len(out)
        if entry_total > max_entry_bytes:
            raise ValueError(
                f"Decompressed zip entry {entry_name!r} in {label} exceeds "
                f"maximum allowed per-entry size of {max_entry_bytes} bytes"
            )
        if entry_total > remaining_total_bytes:
            raise ValueError(
                f"Decompressed zip archive {label} exceeds maximum allowed "
                f"cumulative size while reading {entry_name!r}"
            )
        chunks.append(out)

    dctx = mod.ZstdDecompressor()

    # Path 1: `zstandard`-style `stream_reader` API
    stream_reader_fn = getattr(dctx, "stream_reader", None)
    if callable(stream_reader_fn):
        try:
            reader_cm = stream_reader_fn(raw_slice, closefd=False)
        except TypeError:
            reader_cm = stream_reader_fn(raw_slice)
        try:
            with reader_cm as reader:
                while True:
                    to_read = min(chunk_size, effective_limit - entry_total + 1)
                    out = reader.read(to_read)
                    if not out:
                        break
                    _record_chunk(bytes(out))
        except ValueError:
            raise
        except Exception as exc:
            raise ValueError(
                f"Failed to decompress ZSTD zip entry {entry_name!r} in {label}: {exc}"
            ) from exc
        return b"".join(chunks)

    # Path 2: PEP 784 (`compression.zstd` / `backports.zstd`) and `pyzstd` streaming `decompress(..., max_length=...)`
    decompress_fn = getattr(dctx, "decompress", None)
    if callable(decompress_fn):
        decomp: Any = dctx
        pending = b""
        try:
            while True:
                to_read = min(chunk_size, effective_limit - entry_total + 1)
                if getattr(decomp, "eof", False):
                    unused = getattr(decomp, "unused_data", b"")
                    if unused:
                        pending = bytes(unused) + pending
                    if not pending:
                        pending = raw_slice.read(chunk_size)
                    if not pending:
                        break
                    decomp = mod.ZstdDecompressor()

                if getattr(decomp, "needs_input", True):
                    if pending:
                        in_chunk = pending
                        pending = b""
                    else:
                        in_chunk = raw_slice.read(chunk_size)
                        if not in_chunk:
                            if not getattr(decomp, "eof", False):
                                raise ValueError(
                                    f"Truncated ZSTD zip entry {entry_name!r} in {label}"
                                )
                            break
                else:
                    in_chunk = b""

                out = decomp.decompress(in_chunk, max_length=to_read)
                if out:
                    _record_chunk(bytes(out))
                elif not in_chunk and not getattr(decomp, "eof", False):
                    raise ValueError(
                        f"Truncated ZSTD zip entry {entry_name!r} in {label}"
                    )
        except ValueError:
            raise
        except Exception as exc:
            raise ValueError(
                f"Failed to decompress ZSTD zip entry {entry_name!r} in {label}: {exc}"
            ) from exc
        return b"".join(chunks)

    raise ValueError(
        f"Cannot safely decompress ZSTD zip entry {entry_name!r} in {label}: "
        "loaded ZSTD backend does not expose bounded streaming decompression."
    )


def read_zip_zstd_entry_bytes_bounded(
    zf: zipfile.ZipFile,
    info: zipfile.ZipInfo,
    *,
    archive_path: str | Path | None = None,
    max_entry_bytes: int = DEFAULT_MAX_ZIP_ENTRY_BYTES,
    remaining_total_bytes: int = DEFAULT_MAX_DECOMPRESSED_BYTES,
    chunk_size: int = DEFAULT_READ_CHUNK_BYTES,
) -> bytes:
    """Parse ZIP local header and stream-decompress a ZSTD (method 93) entry with strict byte caps."""
    _validate_positive_int("max_entry_bytes", max_entry_bytes)
    _validate_positive_int("chunk_size", chunk_size)
    if remaining_total_bytes < 0:
        raise ValueError(
            f"remaining_total_bytes must be non-negative, got {remaining_total_bytes}"
        )

    label = str(archive_path or zf.filename or "<zip>")
    if info.compress_type != ZIP_ZSTANDARD:
        raise ValueError(
            f"Zip entry {info.filename!r} in {label} uses unsupported compression "
            f"method {info.compress_type} (expected ZSTD method {ZIP_ZSTANDARD})"
        )
    if info.flag_bits & 0x1:
        raise ValueError(
            f"Encrypted ZSTD zip entry {info.filename!r} in {label} is not supported"
        )

    fp = getattr(zf, "fp", None)
    if fp is None:
        raise ValueError(f"Zip archive {label} is closed")

    saved_pos = fp.tell()
    try:
        fp.seek(info.header_offset)
        lfh = fp.read(_ZIP_LOCAL_HEADER_STRUCT.size)
        if len(lfh) != _ZIP_LOCAL_HEADER_STRUCT.size:
            raise zipfile.BadZipFile(
                f"Truncated local file header for {info.filename!r} in {label}"
            )
        (
            sig,
            _ver,
            lfh_flags,
            lfh_method,
            _mtime,
            _mdate,
            _crc,
            _csize,
            _usize,
            fname_len,
            extra_len,
        ) = _ZIP_LOCAL_HEADER_STRUCT.unpack(lfh)
        if sig != _ZIP_LOCAL_HEADER_SIGNATURE:
            raise zipfile.BadZipFile(
                f"Invalid local file header signature for {info.filename!r} in {label}"
            )
        if lfh_flags & 0x1:
            raise ValueError(
                f"Encrypted ZSTD zip entry {info.filename!r} in {label} is not supported"
            )
        if lfh_method != ZIP_ZSTANDARD:
            raise ValueError(
                f"Local header compression method mismatch for {info.filename!r} in {label}: "
                f"{lfh_method} != {ZIP_ZSTANDARD}"
            )
        skip_len = fname_len + extra_len
        skipped = fp.read(skip_len)
        if len(skipped) != skip_len:
            raise zipfile.BadZipFile(
                f"Truncated local header metadata for {info.filename!r} in {label}"
            )

        comp_size = int(info.compress_size)
        if comp_size < 0:
            raise ValueError(
                f"Invalid negative compressed size for {info.filename!r} in {label}"
            )
        raw_slice = _BoundedFileSlice(fp, comp_size)
        raw = _decompress_zstd_slice_bounded(
            raw_slice,
            entry_name=info.filename,
            label=label,
            max_entry_bytes=max_entry_bytes,
            remaining_total_bytes=remaining_total_bytes,
            chunk_size=chunk_size,
        )
    finally:
        fp.seek(saved_pos)

    expected_crc = int(info.CRC) & 0xFFFFFFFF
    actual_crc = zlib.crc32(raw) & 0xFFFFFFFF
    if actual_crc != expected_crc:
        raise zipfile.BadZipFile(
            f"Bad CRC-32 for ZSTD zip entry {info.filename!r} in {label}"
        )
    return raw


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

    try:
        fh = zf.open(info, "r")
    except NotImplementedError as exc:
        if info.compress_type == ZIP_ZSTANDARD:
            return read_zip_zstd_entry_bytes_bounded(
                zf,
                info,
                archive_path=archive_path,
                max_entry_bytes=max_entry_bytes,
                remaining_total_bytes=remaining_total_bytes,
                chunk_size=chunk_size,
            )
        raise ValueError(
            f"Unsupported zip compression method {info.compress_type} for "
            f"{info.filename!r} in {label}"
        ) from exc

    with fh:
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
