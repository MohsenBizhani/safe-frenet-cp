"""Atomic, verifiable resume checkpoints that survive a power cut.

``save_checkpoint(state, run_dir / "last.pt")``:

1. serializes ``state`` in memory (a serialization error never touches disk);
2. writes ``last.pt.tmp``, flushes and ``fsync``s it;
3. renames the existing ``last.pt`` to ``last.prev.pt``;
4. renames ``last.pt.tmp`` to ``last.pt`` with ``os.replace``;
5. writes the sidecar ``last.pt.json`` (``bytes``, ``sha256``) the same way.

Every file is fully on disk before any rename, so after a crash each of
``last.pt`` and ``last.prev.pt`` is either absent or complete. ``load_checkpoint``
tries ``last.pt`` and then ``last.prev.pt``. A candidate is accepted when its
SHA-256 matches either sidecar, or, if no sidecar matches (a crash between steps 4
and 5), when it deserializes cleanly. Windows cannot ``fsync`` a directory, so
there the durability of a rename relies on NTFS journaling; the ``.prev`` copy
covers a rename lost in a crash.

Checkpoints are loaded with ``torch.load(weights_only=True)``, so they may only
hold tensors and plain Python containers. ``capture_rng_state`` converts the
NumPy state accordingly.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import random
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import torch

FORMAT_VERSION = 1


class CheckpointError(RuntimeError):
    """No usable checkpoint, or one that does not match the current run."""


# -- atomic files -------------------------------------------------------------


def fsync_directory(directory: Path) -> None:
    """Best-effort ``fsync`` of a directory entry; a no-op where unsupported (Windows)."""
    if os.name == "nt":
        return
    try:
        fd = os.open(directory, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def _write_synced(path: Path, data: bytes) -> None:
    with open(path, "wb") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())


def atomic_write_bytes(path: str | Path, data: bytes) -> None:
    """Write ``data`` to ``path`` via ``path.tmp`` → fsync → ``os.replace``."""
    path = Path(path)
    tmp_path = path.with_name(path.name + ".tmp")
    try:
        _write_synced(tmp_path, data)
        os.replace(tmp_path, path)
    except BaseException:
        _remove_quietly(tmp_path)
        raise
    fsync_directory(path.parent)


def atomic_write_json(path: str | Path, obj: Any) -> None:
    """Atomically write ``obj`` as indented UTF-8 JSON."""
    atomic_write_bytes(path, (json.dumps(obj, indent=2, sort_keys=True) + "\n").encode("utf-8"))


def _remove_quietly(path: Path) -> None:
    try:
        path.unlink()
    except OSError:
        pass


# -- hashing and RNG ----------------------------------------------------------


def _canonical(value: Any) -> Any:
    if isinstance(value, Path):
        return value.as_posix()
    if isinstance(value, Mapping):
        return {str(key): _canonical(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_canonical(item) for item in value]
    return value


def config_hash(config: Mapping[str, Any]) -> str:
    """SHA-256 of the canonical JSON form (sorted keys, ``Path`` as POSIX string)."""
    text = json.dumps(_canonical(config), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def file_sha256(path: str | Path, chunk_bytes: int = 1 << 24) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while chunk := handle.read(chunk_bytes):
            digest.update(chunk)
    return digest.hexdigest()


def capture_rng_state() -> dict[str, Any]:
    """Python, NumPy (legacy global), torch CPU and CUDA RNG states, safe for weights_only."""
    numpy_state = np.random.get_state(legacy=False)
    state = {
        "python": random.getstate(),
        "numpy": {
            "bit_generator": numpy_state["bit_generator"],
            "key": torch.from_numpy(numpy_state["state"]["key"].astype(np.int64)),
            "pos": int(numpy_state["state"]["pos"]),
            "has_gauss": int(numpy_state["has_gauss"]),
            "gauss": float(numpy_state["gauss"]),
        },
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }
    return state


def restore_rng_state(state: Mapping[str, Any]) -> None:
    """Inverse of :func:`capture_rng_state`. CUDA states are restored only if CUDA is present."""
    python_state = state["python"]
    random.setstate((python_state[0], tuple(python_state[1]), python_state[2]))
    numpy_state = state["numpy"]
    np.random.set_state(
        {
            "bit_generator": numpy_state["bit_generator"],
            "state": {
                "key": numpy_state["key"].numpy().astype(np.uint32),
                "pos": int(numpy_state["pos"]),
            },
            "has_gauss": int(numpy_state["has_gauss"]),
            "gauss": float(numpy_state["gauss"]),
        }
    )
    torch.set_rng_state(state["torch"])
    if state.get("cuda") and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])


# -- save / load --------------------------------------------------------------


def prev_path(path: str | Path) -> Path:
    """``last.pt`` → ``last.prev.pt``."""
    path = Path(path)
    return path.with_name(f"{path.stem}.prev{path.suffix}")


def sidecar_path(path: str | Path) -> Path:
    """``last.pt`` → ``last.pt.json``."""
    path = Path(path)
    return path.with_name(path.name + ".json")


def save_checkpoint(state: Mapping[str, Any], path: str | Path, timing_log=None) -> dict:
    """Save ``state`` atomically to ``path``, keeping the previous file as ``*.prev*``.

    Args:
        state: Tensors and plain containers only. ``format_version`` is added.
        path: Target, for example ``run_dir / "last.pt"``.
        timing_log: Optional :class:`src.runtime.timing.TimingLog`; receives
            ``checkpoint/serialize``, ``checkpoint/fsync`` and ``checkpoint/replace``.

    Returns:
        The sidecar content: ``bytes``, ``sha256`` and ``format_version``.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(path.name + ".tmp")

    def _timed(substage, start):
        if timing_log is not None:
            timing_log.add("checkpoint", substage, time.perf_counter() - start)

    start = time.perf_counter()
    buffer = io.BytesIO()
    torch.save({**state, "format_version": FORMAT_VERSION}, buffer)
    data = buffer.getvalue()
    sidecar = {
        "bytes": len(data),
        "sha256": hashlib.sha256(data).hexdigest(),
        "format_version": FORMAT_VERSION,
    }
    _timed("serialize", start)

    start = time.perf_counter()
    try:
        _write_synced(tmp_path, data)
    except BaseException:
        _remove_quietly(tmp_path)
        raise
    _timed("fsync", start)

    start = time.perf_counter()
    if path.exists():
        os.replace(path, prev_path(path))
        if sidecar_path(path).exists():
            os.replace(sidecar_path(path), sidecar_path(prev_path(path)))
    os.replace(tmp_path, path)
    fsync_directory(path.parent)
    atomic_write_json(sidecar_path(path), sidecar)
    _timed("replace", start)
    return sidecar


def _known_hashes(path: Path) -> set[str]:
    hashes = set()
    for candidate in (sidecar_path(path), sidecar_path(prev_path(path))):
        try:
            hashes.add(json.loads(candidate.read_text(encoding="utf-8"))["sha256"])
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return hashes


def load_checkpoint(path: str | Path, map_location="cpu") -> tuple[dict, Path]:
    """Load the newest usable checkpoint: ``path``, else its ``*.prev*`` copy.

    Returns:
        ``(state, used_path)``.

    Raises:
        CheckpointError: Neither file is usable; the message lists each reason.
    """
    path = Path(path)
    known = _known_hashes(path)
    reasons = []
    for candidate in (path, prev_path(path)):
        if not candidate.is_file():
            reasons.append(f"{candidate}: missing")
            continue
        try:
            data = candidate.read_bytes()
            matches_sidecar = hashlib.sha256(data).hexdigest() in known
            state = torch.load(io.BytesIO(data), map_location=map_location, weights_only=True)
        except Exception as error:  # noqa: BLE001 - every failure means "unusable"
            reasons.append(f"{candidate}: unreadable ({type(error).__name__}: {error})")
            continue
        if not isinstance(state, dict) or state.get("format_version") != FORMAT_VERSION:
            reasons.append(f"{candidate}: not a format-{FORMAT_VERSION} checkpoint")
            continue
        if not matches_sidecar:
            print(f"WARNING: {candidate} matches no sidecar hash but loads cleanly; using it.")
        return state, candidate
    raise CheckpointError("no usable checkpoint:\n  " + "\n  ".join(reasons))


def check_resume_compatible(
    state: Mapping[str, Any],
    expected_config_hash: str,
    expected_cache_sha256: str | None = None,
    allow_config_change: bool = False,
) -> None:
    """Refuse to resume a run whose config or cache differs from the checkpoint's."""
    problems = []
    if state.get("config_hash") != expected_config_hash:
        problems.append(
            f"config hash {state.get('config_hash')} != current {expected_config_hash}"
        )
    if state.get("cache_manifest_sha256") != expected_cache_sha256:
        problems.append(
            f"cache manifest {state.get('cache_manifest_sha256')} != current "
            f"{expected_cache_sha256}"
        )
    if not problems:
        return
    if allow_config_change:
        print("WARNING: resuming despite " + "; ".join(problems))
        return
    raise CheckpointError(
        "refusing to resume: " + "; ".join(problems) + " (use --allow-config-change)"
    )
