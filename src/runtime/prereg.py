"""The ``val_final`` lock (requirements.md R1.4).

Any script that touches ``val_final`` calls :func:`require_val_final_access`. It
refuses unless the preregistration file is committed, the git working tree has
no uncommitted changes to tracked files, and the file lists the SHA-256 of every
checkpoint and the analysis config hash in use. Every granted access is appended
to ``runs/val_final_access.jsonl``.

The preregistration is a Markdown file with one fenced ``json`` block, e.g.::

    ```json
    {"checkpoint_sha256": ["<64 hex>", "..."], "analysis_config_sha256": "<64 hex>"}
    ```
"""

from __future__ import annotations

import json
import re
import subprocess
from collections.abc import Iterable
from pathlib import Path

from src.runtime.timing import utc_timestamp

VAL_FINAL_SPLIT = "val_final"
ACCESS_LOG = Path("runs") / "val_final_access.jsonl"
_JSON_BLOCK = re.compile(r"```json\s*(\{.*?\})\s*```", re.DOTALL)


class ValFinalLocked(PermissionError):
    """``val_final`` may not be evaluated in the current state."""


def _git(args: list[str], cwd: Path) -> str:
    result = subprocess.run(["git", *args], check=False, capture_output=True, text=True, cwd=cwd)
    if result.returncode != 0:
        raise ValFinalLocked(f"git {' '.join(args)} failed: {result.stderr.strip()}")
    return result.stdout


def read_preregistration(path: Path) -> dict:
    match = _JSON_BLOCK.search(path.read_text(encoding="utf-8"))
    if match is None:
        raise ValFinalLocked(f"{path} has no ```json block")
    data = json.loads(match.group(1))
    for key in ("checkpoint_sha256", "analysis_config_sha256"):
        if key not in data:
            raise ValFinalLocked(f"{path} does not record {key}")
    return data


def require_val_final_access(
    split: str,
    prereg: Path | None,
    checkpoint_sha256: Iterable[str],
    analysis_config_sha256: str | None,
    purpose: str,
    repo: Path | None = None,
    access_log: Path = ACCESS_LOG,
) -> None:
    """Return silently for other splits; for ``val_final`` enforce the lock or raise.

    ``analysis_config_sha256=None`` skips the config check (prediction export,
    which computes no statistics).
    """
    if split != VAL_FINAL_SPLIT:
        return
    if prereg is None:
        raise ValFinalLocked("val_final is locked: pass --prereg docs/preregistration.md")
    repo = repo or Path(__file__).resolve().parents[2]
    prereg = Path(prereg).resolve()
    relative = prereg.relative_to(repo.resolve()).as_posix()
    if not _git(["ls-files", "--", relative], repo).strip():
        raise ValFinalLocked(f"{relative} is not committed")
    dirty = _git(["status", "--porcelain", "--untracked-files=no"], repo).strip()
    if dirty:
        raise ValFinalLocked(f"uncommitted changes to tracked files:\n{dirty}")
    data = read_preregistration(prereg)
    missing = sorted(set(checkpoint_sha256) - set(data["checkpoint_sha256"]))
    if missing:
        raise ValFinalLocked(f"checkpoints not in {relative}: {missing}")
    if (
        analysis_config_sha256 is not None
        and data["analysis_config_sha256"] != analysis_config_sha256
    ):
        raise ValFinalLocked(
            f"analysis config {analysis_config_sha256} differs from the preregistered "
            f"{data['analysis_config_sha256']}"
        )
    record = {
        "ts": utc_timestamp(),
        "purpose": purpose,
        "commit": _git(["rev-parse", "HEAD"], repo).strip(),
        "prereg": relative,
        "checkpoint_sha256": sorted(set(checkpoint_sha256)),
        "analysis_config_sha256": analysis_config_sha256,
    }
    access_log = access_log if access_log.is_absolute() else repo / access_log
    access_log.parent.mkdir(parents=True, exist_ok=True)
    with open(access_log, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(record) + "\n")
