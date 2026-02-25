"""Shared utilities for data collection scripts."""

import re
import time
from datetime import datetime, timedelta
from pathlib import Path

import requests

MAX_RETRIES = 3
BACKOFF_DELAYS = [5, 15, 45]
FRESHNESS_DAYS = 7
MAX_RESPONSE_SIZE = 200_000_000  # 200 MB max download


def is_fresh(path: Path, max_age_days: int = FRESHNESS_DAYS) -> bool:
    """Check if a file exists and was modified within max_age_days."""
    if not path.exists():
        return False
    mtime = datetime.fromtimestamp(path.stat().st_mtime)
    return datetime.now() - mtime < timedelta(days=max_age_days)


def retry_request(url: str, **kwargs) -> requests.Response:
    """Make an HTTP request with retry logic and exponential backoff.

    Security: disables redirect following by default, enforces response size limits.
    """
    kwargs.setdefault("allow_redirects", False)
    last_exc = None
    for attempt in range(MAX_RETRIES):
        try:
            resp = requests.get(url, **kwargs)
            # Handle redirects manually — only follow same-host redirects
            if resp.is_redirect or resp.is_permanent_redirect:
                from urllib.parse import urlparse
                original_host = urlparse(url).hostname
                redirect_url = resp.headers.get("Location", "")
                redirect_host = urlparse(redirect_url).hostname
                if redirect_host and redirect_host != original_host:
                    raise requests.RequestException(
                        f"Cross-host redirect blocked: {original_host} -> {redirect_host}"
                    )
                resp = requests.get(redirect_url, **kwargs)
            resp.raise_for_status()
            # Enforce response size limit
            if len(resp.content) > MAX_RESPONSE_SIZE:
                raise requests.RequestException(
                    f"Response too large: {len(resp.content)} bytes (max {MAX_RESPONSE_SIZE})"
                )
            return resp
        except requests.RequestException as e:
            last_exc = e
            if attempt < MAX_RETRIES - 1:
                delay = BACKOFF_DELAYS[attempt]
                print(f"  Attempt {attempt + 1} failed ({type(e).__name__}). Retrying in {delay}s...")
                time.sleep(delay)
    raise last_exc


def sanitize_for_log(s: str, max_length: int = 200) -> str:
    """Strip control characters and truncate for safe log output."""
    cleaned = re.sub(r"[\x00-\x1f\x7f-\x9f]", "", s)
    if len(cleaned) > max_length:
        return cleaned[:max_length] + "..."
    return cleaned


def validate_output_dir(output_dir: Path, project_root: Path) -> None:
    """Validate that output directory is under the project data directory."""
    resolved = output_dir.resolve()
    allowed = (project_root / "data").resolve()
    if not str(resolved).startswith(str(allowed)):
        raise ValueError(f"Output directory must be under {allowed}, got {resolved}")
