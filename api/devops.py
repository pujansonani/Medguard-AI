import json
import time
import os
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

def github(path):
    now = time.time()
    cached = CACHE.get(path)

    if cached and now - cached["time"] < CACHE_TTL:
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


@router.get("/devops", include_in_schema=False)
def dashboard():
    return FileResponse(ROOT / "web" / "devops.html")


@router.get("/devops/data")
def devops_data():
    endpoints = {
        "repository": "",
        "workflows": "/actions/runs?per_page=100",
        "commits": "/commits?per_page=30",
        "branches": "/branches?per_page=100",
        "pull_requests": "/pulls?state=all&per_page=50",
        "releases": "/releases?per_page=20",
        "release_jobs": "/actions/runs/47110991666/jobs"
    }

    keys = list(endpoints)

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(
            github,
            [endpoints[k] for k in keys]
        ))

    return {
        "repository_url": f"https://github.com/{REPO}",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        **dict(zip(keys, results))
    }
