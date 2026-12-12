#!/usr/bin/env python3
"""Commit and push processed data and archived source tracks periodically."""

import argparse
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Tuple


PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data" / "processed"
ARCHIVE_DIR = PROJECT_DIR / "data" / "processed_archive"
RAW_DIR = PROJECT_DIR / "data" / "raw_remixes"
MAX_FILE_SIZE = 95 * 1024 * 1024


def sync_directories(repo_root: Path) -> Tuple[Path, ...]:
    return (DATA_DIR, ARCHIVE_DIR, RAW_DIR)


def sync_pathspecs(repo_root: Path) -> Tuple[str, ...]:
    return tuple(path.relative_to(repo_root).as_posix() for path in sync_directories(repo_root))


def is_within_sync_paths(path: str, pathspecs: Tuple[str, ...]) -> bool:
    return any(path == pathspec or path.startswith(pathspec + "/") for pathspec in pathspecs)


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
        upstream = git(repo_root, "rev-parse", "--abbrev-ref", "--symbolic-full-name", "@{upstream}").stdout.strip()
    except RuntimeError as error:
        raise RuntimeError("This branch needs an upstream remote before syncing (for example: git push -u origin <branch>).") from error

    fetched = git(repo_root, "fetch", "--quiet", check=False)
    if fetched.returncode:
        detail = fetched.stderr.strip() or fetched.stdout.strip()
        raise RuntimeError(f"Could not fetch the latest {upstream}: {detail or 'git fetch failed'}")

    counts = git(repo_root, "rev-list", "--left-right", "--count", f"{upstream}...HEAD").stdout.split()
    behind, ahead = (int(value) for value in counts)
    if behind:
        raise RuntimeError(
            f"Local branch is {behind} commit(s) behind {upstream} after fetching. "
            "Synchronize it with the upstream before syncing generated data."
        )
    return upstream, ahead


def check_startup(repo_root: Path, pathspecs: Tuple[str, ...]) -> Tuple[str, str]:
    branch = git(repo_root, "branch", "--show-current").stdout.strip()
    if not branch:
        raise RuntimeError("Run this script from a checked-out branch, not detached HEAD.")

    upstream, ahead = fetch_and_check_upstream(repo_root)
    if ahead:
        unpushed_paths = git(repo_root, "diff", "--name-only", f"{upstream}..HEAD").stdout.splitlines()
        helper_path = Path(__file__).resolve().relative_to(repo_root).as_posix()
        allowed_paths = {helper_path}
        if any(not is_within_sync_paths(path, pathspecs) for path in unpushed_paths if path not in allowed_paths):
            raise RuntimeError(
                f"Local branch has {ahead} unpushed commit(s) with unrelated changes. "
                "Push or synchronize those changes before starting this script."
            )
    return branch, git(repo_root, "rev-parse", "HEAD").stdout.strip()


def sync_once(repo_root: Path, pathspecs: Tuple[str, ...], expected_head: str) -> Tuple[str, bool]:
    current_head = git(repo_root, "rev-parse", "HEAD").stdout.strip()
    if current_head != expected_head:
        raise RuntimeError("HEAD changed outside this script. Stopping to avoid pushing unrelated commits.")

    changes = git(repo_root, "status", "--porcelain", "--untracked-files=all", "--", *pathspecs).stdout
    if not changes:
        print("No raw, processed-data, or archive changes.", flush=True)
        return expected_head, False

    directories = [path for path in sync_directories(repo_root) if path.is_dir()]
    if not directories:
        print("Processed-data and archive directories not found.", flush=True)
        return expected_head, False

    if any(path.name.startswith(".tmp_") for directory in directories for path in directory.rglob("*")):
        print("A temporary output file is present; waiting for the current write to finish.", flush=True)
        return expected_head, False

    oversized = [
        path for directory in directories for path in directory.rglob("*")
        if path.is_file() and path.stat().st_size > MAX_FILE_SIZE
    ]
    if oversized:
        for path in oversized:
            print(f"Skipping sync: {path} exceeds 95 MiB; use Git LFS for large audio files.", flush=True)
        return expected_head, False

    git(repo_root, "add", "-A", "--", *pathspecs)
    staged_paths = git(repo_root, "diff", "--cached", "--name-only", "--", *pathspecs).stdout.splitlines()
    if any(not is_within_sync_paths(path, pathspecs) for path in staged_paths):
        raise RuntimeError("Unexpected processed-data path detected; refusing to commit.")

    fetch_and_check_upstream(repo_root)
    message = "data: sync raw, processed, and archived audio " + datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    git(repo_root, "commit", "--only", "-m", message, "--", *pathspecs)
    expected_head = git(repo_root, "rev-parse", "HEAD").stdout.strip()
    print(f"Committed raw, processed, and archived audio: {expected_head[:12]}", flush=True)
    return expected_head, True


def push(repo_root: Path, expected_head: str) -> bool:
    if git(repo_root, "rev-parse", "HEAD").stdout.strip() != expected_head:
        raise RuntimeError("HEAD changed outside this script. Stopping before pushing unrelated commits.")
    result = git(repo_root, "push", check=False)
    if result.returncode:
        print(f"Push failed; will retry next cycle: {(result.stderr or result.stdout).strip()}", flush=True)
        return False
    print("Pushed generated-data commit to the configured upstream.", flush=True)
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--interval", type=float, default=120, help="seconds between checks (default: 120)")
    parser.add_argument("--once", action="store_true", help="check, commit, and push once, then exit")
    args = parser.parse_args()
    if args.interval <= 0:
        parser.error("--interval must be greater than zero")

    try:
        repo_root = Path(git(PROJECT_DIR, "rev-parse", "--show-toplevel").stdout.strip())
        pathspecs = sync_pathspecs(repo_root)
        branch, expected_head = check_startup(repo_root, pathspecs)
        print(f"Watching {', '.join(pathspecs)} on {branch}; interval: {args.interval:g}s", flush=True)

        pending_push = False
        while True:
            expected_head, created_commit = sync_once(repo_root, pathspecs, expected_head)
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
        print(f"Sync stopped: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())