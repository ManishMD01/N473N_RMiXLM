#!/usr/bin/env python3
"""Commit and push completed training checkpoints periodically."""

import argparse
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Tuple


PROJECT_DIR = Path(__file__).resolve().parent
CHECKPOINT_DIR = PROJECT_DIR / "checkpoints"
MAX_FILE_SIZE = 95 * 1024 * 1024


def git(repo_root: Path, *args: str, check: bool = True) -> subprocess.CompletedProcess:
    result = subprocess.run(
        ["git", "-C", str(repo_root), *args],
        check=False,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        universal_newlines=True,
    )
    if check and result.returncode:
        detail = result.stderr.strip() or result.stdout.strip()
        raise RuntimeError(detail or f"git {' '.join(args)} failed")
    return result


def fetch_and_check_upstream(repo_root: Path) -> Tuple[str, int]:
    try:
        upstream = git(
            repo_root,
            "rev-parse",
            "--abbrev-ref",
            "--symbolic-full-name",
            "@{upstream}",
        ).stdout.strip()
    except RuntimeError as error:
        raise RuntimeError(
            "This branch needs an upstream remote before syncing "
            "(for example: git push -u origin <branch>)."
        ) from error

    fetched = git(repo_root, "fetch", "--quiet", check=False)
    if fetched.returncode:
        detail = fetched.stderr.strip() or fetched.stdout.strip()
        raise RuntimeError(f"Could not fetch the latest {upstream}: {detail or 'git fetch failed'}")

    counts = git(repo_root, "rev-list", "--left-right", "--count", f"{upstream}...HEAD").stdout.split()
    behind, ahead = (int(value) for value in counts)
    if behind:
        raise RuntimeError(
            f"Local branch is {behind} commit(s) behind {upstream} after fetching. "
            "Synchronize it with the upstream before syncing checkpoints."
        )
    return upstream, ahead


def checkpoint_pathspec(repo_root: Path) -> str:
    relative_dir = CHECKPOINT_DIR.relative_to(repo_root).as_posix()
    return f":(glob){relative_dir}/*.pt"


def check_startup(repo_root: Path, pathspec: str) -> Tuple[str, str]:
    branch = git(repo_root, "branch", "--show-current").stdout.strip()
    if not branch:
        raise RuntimeError("Run this script from a checked-out branch, not detached HEAD.")

    upstream, ahead = fetch_and_check_upstream(repo_root)
    if ahead:
        unpushed_paths = git(repo_root, "diff", "--name-only", f"{upstream}..HEAD").stdout.splitlines()
        helper_path = Path(__file__).resolve().relative_to(repo_root).as_posix()
        guide_path = (PROJECT_DIR / "TRAINING_GUIDE.md").relative_to(repo_root).as_posix()
        allowed_paths = {helper_path, guide_path}
        sync_prefix = pathspec.partition("glob)")[2][:-len("*.pt")]
        if any(
            not (path.startswith(sync_prefix) and path.endswith(".pt"))
            and path not in allowed_paths
            for path in unpushed_paths
        ):
            raise RuntimeError(
                f"Local branch has {ahead} unpushed commit(s) with unrelated changes. "
                "Push or synchronize those changes before starting this script."
            )
    return branch, git(repo_root, "rev-parse", "HEAD").stdout.strip()


def checkpoint_stats() -> Dict[str, Tuple[int, int]]:
    if not CHECKPOINT_DIR.is_dir():
        return {}
    stats = {}
    for path in CHECKPOINT_DIR.glob("*.pt"):
        if path.is_file():
            stat = path.stat()
            stats[path.name] = (stat.st_size, stat.st_mtime_ns)
    return stats


def is_stable(previous: Dict[str, Tuple[int, int]], current: Dict[str, Tuple[int, int]]) -> bool:
    return previous == current


def is_lfs_file(repo_root: Path, path: Path) -> bool:
    relative_path = path.relative_to(repo_root).as_posix()
    result = git(repo_root, "check-attr", "filter", "--", relative_path)
    return result.stdout.rstrip().endswith(": filter: lfs")


def sync_once(
    repo_root: Path,
    pathspec: str,
    expected_head: str,
    previous_stats: Dict[str, Tuple[int, int]],
) -> Tuple[str, bool, Dict[str, Tuple[int, int]]]:
    current_head = git(repo_root, "rev-parse", "HEAD").stdout.strip()
    if current_head != expected_head:
        raise RuntimeError("HEAD changed outside this script. Stopping to avoid pushing unrelated commits.")

    changes = git(
        repo_root,
        "status",
        "--porcelain",
        "--untracked-files=all",
        "--",
        pathspec,
    ).stdout
    if not changes:
        print("No checkpoint changes.", flush=True)
        return expected_head, False, checkpoint_stats()

    current_stats = checkpoint_stats()
    if not is_stable(previous_stats, current_stats):
        print("A checkpoint is being written or changed; waiting for it to finish.", flush=True)
        return expected_head, False, current_stats

    oversized = [
        CHECKPOINT_DIR / name
        for name, (size, _) in current_stats.items()
        if size > MAX_FILE_SIZE and not is_lfs_file(repo_root, CHECKPOINT_DIR / name)
    ]
    if oversized:
        for path in oversized:
            print(
                f"Skipping sync: {path} exceeds 95 MiB and is not configured for Git LFS.",
                flush=True,
            )
        return expected_head, False, current_stats

    git(repo_root, "add", "-A", "--", pathspec)
    staged_paths = git(repo_root, "diff", "--cached", "--name-only", "--", pathspec).stdout.splitlines()
    if not staged_paths:
        print("No checkpoint changes to commit.", flush=True)
        return expected_head, False, current_stats

    fetch_and_check_upstream(repo_root)
    message = "model: sync training checkpoints " + datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    git(repo_root, "commit", "--only", "-m", message, "--", pathspec)
    expected_head = git(repo_root, "rev-parse", "HEAD").stdout.strip()
    print(f"Committed training checkpoints: {expected_head[:12]}", flush=True)
    return expected_head, True, current_stats


def push(repo_root: Path, expected_head: str) -> bool:
    if git(repo_root, "rev-parse", "HEAD").stdout.strip() != expected_head:
        raise RuntimeError("HEAD changed outside this script. Stopping before pushing unrelated commits.")
    result = git(repo_root, "push", check=False)
    if result.returncode:
        detail = (result.stderr or result.stdout).strip()
        print(f"Push failed; will retry next cycle: {detail}", flush=True)
        return False
    print("Pushed checkpoint commit to the configured upstream.", flush=True)
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--interval", type=float, default=30, help="seconds between checks (default: 30)")
    parser.add_argument("--once", action="store_true", help="check, commit, and push once, then exit")
    args = parser.parse_args()
    if args.interval <= 0:
        parser.error("--interval must be greater than zero")

    try:
        repo_root = Path(git(PROJECT_DIR, "rev-parse", "--show-toplevel").stdout.strip())
        pathspec = checkpoint_pathspec(repo_root)
        branch, expected_head = check_startup(repo_root, pathspec)
        print(
            f"Watching {pathspec} on {branch}; interval: {args.interval:g}s",
            flush=True,
        )

        pending_push = False
        previous_stats = checkpoint_stats()
        while True:
            expected_head, created_commit, previous_stats = sync_once(
                repo_root,
                pathspec,
                expected_head,
                previous_stats,
            )
            pending_push = pending_push or created_commit
            if pending_push and push(repo_root, expected_head):
                pending_push = False
            if args.once:
                return 0
            time.sleep(args.interval)
    except KeyboardInterrupt:
        print("Stopped.", flush=True)
        return 0
    except (OSError, RuntimeError) as error:
        print(f"Checkpoint sync stopped: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
