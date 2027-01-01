"""The ``val_final`` lock (requirements.md R1.4).

Any script that touches ``val_final`` calls :func:`require_val_final_access`. It
refuses unless the preregistration file is committed, the git working tree has
no uncommitted changes to tracked files, the code under ``CODE_PATHS`` is the same
as at the preregistered commit, and the file lists the SHA-256 of every checkpoint
and the analysis config hash in use. Every granted access is appended to
``runs/val_final_access.jsonl``.

The preregistration is a Markdown file with one fenced ``json`` block (print it with
``scripts/prereg_values.py``), e.g.::

    ```json
    {"code_commit": "<40 hex>",
     "checkpoint_sha256": ["<64 hex>", "..."],
     "analysis_config_sha256": ["<64 hex>", "..."]}
    ```

Each analysis (script and checkpoint) has its own config hash, so the list holds
one per preregistered analysis.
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
CODE_PATHS = ("src", "scripts", "cpp", "splits")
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
    for key in ("code_commit", "checkpoint_sha256", "analysis_config_sha256"):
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
    changed = _git(["diff", "--name-only", data["code_commit"], "HEAD", "--", *CODE_PATHS], repo)
    if changed.strip():
        raise ValFinalLocked(
            f"code changed since the preregistered commit {data['code_commit']}:\n{changed}"
        )
    missing = sorted(set(checkpoint_sha256) - set(data["checkpoint_sha256"]))
    if missing:
        raise ValFinalLocked(f"checkpoints not in {relative}: {missing}")
    allowed = data["analysis_config_sha256"]
    allowed = [allowed] if isinstance(allowed, str) else list(allowed)
    if analysis_config_sha256 is not None and analysis_config_sha256 not in allowed:
        raise ValFinalLocked(
            f"analysis config {analysis_config_sha256} is not one of the preregistered {allowed}"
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
