#!/usr/bin/env python3
"""Commit and push newly generated files in data/processed periodically."""

import argparse
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Tuple


PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data" / "processed"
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


def check_startup(repo_root: Path, pathspec: str) -> Tuple[str, str]:
    branch = git(repo_root, "branch", "--show-current").stdout.strip()
    if not branch:
        raise RuntimeError("Run this script from a checked-out branch, not detached HEAD.")

    upstream, ahead = fetch_and_check_upstream(repo_root)
    if ahead:
        unpushed_paths = git(repo_root, "diff", "--name-only", f"{upstream}..HEAD").stdout.splitlines()
        helper_path = Path(__file__).resolve().relative_to(repo_root).as_posix()
        allowed_paths = {helper_path}
        if any(path != pathspec and not path.startswith(pathspec + "/") for path in unpushed_paths if path not in allowed_paths):
            raise RuntimeError(
                f"Local branch has {ahead} unpushed commit(s) with unrelated changes. "
                "Push or synchronize those changes before starting this script."
            )
    return branch, git(repo_root, "rev-parse", "HEAD").stdout.strip()


def sync_once(repo_root: Path, pathspec: str, expected_head: str) -> Tuple[str, bool]:
    current_head = git(repo_root, "rev-parse", "HEAD").stdout.strip()
    if current_head != expected_head:
        raise RuntimeError("HEAD changed outside this script. Stopping to avoid pushing unrelated commits.")

    changes = git(repo_root, "status", "--porcelain", "--untracked-files=all", "--", pathspec).stdout
    if not changes:
        print("No generated-data changes.", flush=True)
        return expected_head, False

    if not DATA_DIR.is_dir():
        print(f"Generated-data directory not found: {DATA_DIR}", flush=True)
        return expected_head, False

    if any(path.name.startswith(".tmp_") for path in DATA_DIR.rglob("*")):
        print("A temporary output file is present; waiting for the current write to finish.", flush=True)
        return expected_head, False

    oversized = [path for path in DATA_DIR.rglob("*") if path.is_file() and path.stat().st_size > MAX_FILE_SIZE]
    if oversized:
        for path in oversized:
            print(f"Skipping sync: {path} exceeds 95 MiB; use Git LFS for large audio files.", flush=True)
        return expected_head, False

    git(repo_root, "add", "-A", "--", pathspec)
    staged_paths = git(repo_root, "diff", "--cached", "--name-only", "--", pathspec).stdout.splitlines()
    if any(path != pathspec and not path.startswith(pathspec + "/") for path in staged_paths):
        raise RuntimeError("Unexpected generated-data path detected; refusing to commit.")

    fetch_and_check_upstream(repo_root)
    message = "data: sync generated training pairs " + datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    git(repo_root, "commit", "--only", "-m", message, "--", pathspec)
    expected_head = git(repo_root, "rev-parse", "HEAD").stdout.strip()
    print(f"Committed generated data: {expected_head[:12]}", flush=True)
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
        pathspec = DATA_DIR.relative_to(repo_root).as_posix()
        branch, expected_head = check_startup(repo_root, pathspec)
        print(f"Watching {pathspec} on {branch}; interval: {args.interval:g}s", flush=True)

        pending_push = False
        while True:
            expected_head, created_commit = sync_once(repo_root, pathspec, expected_head)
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