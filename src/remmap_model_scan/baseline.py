"""Baseline suppression and git changed-since helpers."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess

from .model import Finding


def load_baseline(path: Path) -> set[str]:
    """Load a set of finding fingerprints from a baseline JSON file."""
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, dict) and "fingerprints" in data:
        fps = data["fingerprints"]
    elif isinstance(data, list):
        fps = data
    else:
        raise ValueError(f"Invalid baseline format in {path}")
    if not isinstance(fps, list):
        raise ValueError(f"Expected list of fingerprints in {path}")
    return {str(fp) for fp in fps}


def write_baseline(path: Path, findings: list[Finding]) -> int:
    """Write finding fingerprints to a baseline JSON file."""
    fps = sorted({f.fingerprint for f in findings})
    payload = {
        "schema": "remmap-model-scan-baseline/v1",
        "count": len(fps),
        "fingerprints": fps,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return len(fps)


def filter_baseline(findings: list[Finding], baseline_fps: set[str] | None) -> list[Finding]:
    if not baseline_fps:
        return findings
    return [f for f in findings if f.fingerprint not in baseline_fps]


def git_changed_files(git_ref: str, cwd: Path | None = None) -> set[Path]:
    """Return resolved paths of files changed since git_ref (committed, staged, unstaged, untracked)."""
    work_dir = cwd or Path.cwd()
    rev_check = subprocess.run(
        ["git", "rev-parse", "--show-toplevel"],
        cwd=work_dir,
        capture_output=True,
        text=True,
        check=False,
    )
    if rev_check.returncode != 0:
        raise RuntimeError(f"Not a git repository (or git unavailable): {rev_check.stderr.strip()}")
    repo_root = Path(rev_check.stdout.strip()).resolve()

    changed: set[Path] = set()
    cmds = [
        ["git", "diff", "--name-only", "--diff-filter=ACMR", git_ref],
        ["git", "ls-files", "--others", "--exclude-standard"],
    ]
    for cmd in cmds:
        proc = subprocess.run(
            cmd,
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"git command failed ({' '.join(cmd)}): {proc.stderr.strip()}")
        for line in proc.stdout.splitlines():
            line = line.strip()
            if line:
                changed.add((repo_root / line).resolve())
    return changed
