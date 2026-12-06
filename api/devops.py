import json
import time
import os
import subprocess
from urllib.parse import quote
import urllib.request
from datetime import datetime, timezone
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from fastapi import APIRouter
from fastapi.responses import FileResponse

router = APIRouter(tags=["DevOps"])
ROOT = Path(__file__).resolve().parent.parent
REPO = "pujansonani/Medguard-AI"
BASE = f"https://api.github.com/repos/{REPO}"
CACHE = {}
CACHE_TTL = 600

def github(path, refresh=False):
    now = time.time()
    cached = CACHE.get(path)

    recent = path.startswith((
        "/commits?", "/actions/runs?"
    ))
    authenticated = bool(os.getenv("DEVOPS_GITHUB_TOKEN"))

    ttl = CACHE_TTL

    if recent:
        ttl = 60 if authenticated else 300

        if refresh:
            ttl = 15 if authenticated else 180

    if cached and now - cached["time"] < ttl:
        return {
            "data": cached["data"],
            "source": "cache",
            "fetched_at": cached["fetched_at"]
        }

    headers = {
        "Accept": "application/vnd.github+json",
        "User-Agent": "MedGuard-DevOps"
    }

    token = os.getenv("DEVOPS_GITHUB_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"

    try:
        req = urllib.request.Request(
            BASE + path, headers=headers
        )
        with urllib.request.urlopen(req, timeout=10) as response:
            data = json.load(response)

        stamp = datetime.now(timezone.utc).isoformat()

        CACHE[path] = {
            "time": now,
            "data": data,
            "fetched_at": stamp
        }

        return {
            "data": data,
            "source": "live",
            "fetched_at": stamp
        }

    except Exception:
        if cached:
            return {
                "data": cached["data"],
                "source": "stale-cache",
                "fetched_at": cached["fetched_at"]
            }

        return {
            "data": None,
            "source": "unavailable",
            "fetched_at": None
        }




def git_read(*args):
    return subprocess.check_output(
        ["git", "--no-optional-locks", *args],
        cwd=ROOT,
        stderr=subprocess.DEVNULL,
        text=True,
        timeout=5
    ).strip()


def local_git_state():
    if not (ROOT / ".git").exists():
        return {
            "available": False,
            "reason": "Deployed image has no Git working tree."
        }

    try:
        branch = git_read("branch", "--show-current")
        commit = git_read("rev-parse", "HEAD")

        paths = [
            "web", "api", "src", "app",
            "tests", "scripts", "sas",
            ".github", "configs",
            "Dockerfile.demo",
            "Dockerfile.demo.dockerignore",
            "requirements.txt", "pyproject.toml",
            "CHANGELOG.md"
        ]

        changes = git_read(
            "status", "--porcelain=v1",
            "--no-renames",
            "--untracked-files=all",
            "--", *paths
        )

        files = []

        for line in changes.splitlines():
            if len(line) >= 4:
                files.append({
                    "status": line[:2],
                    "file": line[3:]
                })

        ahead = None
        behind = None

        try:
            counts = git_read(
                "rev-list",
                "--left-right", "--count",
                "HEAD...@{upstream}"
            ).split()

            ahead, behind = map(int, counts)

        except Exception:
            pass

        return {
            "available": True,
            "branch": branch or "detached HEAD",
            "commit": commit,
            "message": git_read(
                "log", "-1", "--format=%s"
            ),
            "ahead": ahead,
            "behind": behind,
            "changes": files,
            "changed_count": len(files),
            "checked_at": datetime.now(
                timezone.utc
            ).isoformat()
        }

    except Exception:
        return {
            "available": False,
            "reason": "Local Git information unavailable."
        }


@router.get("/devops/local")
def local_devops_data():
    return local_git_state()


@router.get("/devops", include_in_schema=False)
def dashboard():
    return FileResponse(ROOT / "web" / "devops.html")


@router.get("/devops/data")
def devops_data(refresh: bool = False):
    local = local_git_state()

    branch = (
        local.get("branch")
        or os.getenv("DEVOPS_BRANCH", "main")
    )

    if branch == "detached HEAD":
        branch = "main"

    endpoints = {
        "repository": "",
        "workflows": "/actions/runs?per_page=100",
        "commits": f"/commits?sha={quote(branch, safe='')}&per_page=30",
        "branches": "/branches?per_page=100",
        "pull_requests": "/pulls?state=all&per_page=50",
        "releases": "/releases?per_page=20",
        "release_jobs": "/actions/runs/47110991666/jobs"
    }

    keys = list(endpoints)

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(
            lambda path: github(path, refresh=refresh),
            [endpoints[k] for k in keys]
        ))

    result = dict(zip(keys, results))

    commits = result["commits"]["data"]

    latest_commit = {
        "data": None,
        "source": "unavailable"
    }

    if isinstance(commits, list) and commits:
        sha = commits[0]["sha"]
        latest_commit = github(f"/commits/{sha}")

    return {
        "branch": branch,
        "latest_commit": latest_commit,
        "repository_url": f"https://github.com/{REPO}",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        **result
    }
