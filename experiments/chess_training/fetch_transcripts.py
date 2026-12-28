"""
YouTube Transcript Fetcher for Maxxine Chess Training
======================================================

Fetches transcripts from YouTube chess strategy videos using agent-reach.
These transcripts provide strategic guidance from world-class players
(Bobby Fischer, Garry Kasparov, Magnus Carlsen, etc.) that inform Maxxine's
training strategy.

Usage:
    python fetch_transcripts.py

Requires agent-reach (youtube channel) to be available. YouTube subtitle
downloads are rate-limited by the platform; this module respects those limits.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ..training.pipeline import (
    MAXQINE_ROOT,
    TRANSCRIPT_DIR,
    YOUTUBE_STRATEGY_SOURCES,
)


TRANSCRIPT_DIR = Path(TRANSCRIPT_DIR)


def fetch_transcript(video_url: str, output_dir: Path = TRANSCRIPT_DIR) -> dict[str, Any]:
    """Fetch a YouTube video transcript using agent-reach.

    Parameters
    ----------
    video_url : str
        Full YouTube video URL.
    output_dir : Path
        Directory to save the transcript JSON.

    Returns
    -------
    dict
        Fetch result with status, video metadata, and transcript text if successful.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    import subprocess

    video_id = video_url.split("v=")[-1].split("&")[0]
    output_file = output_dir / f"{video_id}.json"

    # Try agent-reach youtube subtitle
    try:
        result = subprocess.run(
            ["agent-reach", "youtube", "subtitle", video_url],
            capture_output=True,
            text=True,
            timeout=120,
        )
        if result.returncode == 0:
            data = json.loads(result.stdout)
            if data.get("ok") and data.get("items"):
                transcript_text = "\n".join(
                    item.get("text", "") for item in data["items"]
                )
                record = {
                    "video_url": video_url,
                    "video_id": video_id,
                    "status": "success",
                    "fetched_at": __import__("datetime").datetime.utcnow().isoformat(),
                    "transcript": transcript_text,
                    "items": data["items"],
                }
                output_file.write_text(json.dumps(record, indent=2), encoding="utf-8")
                return record
            else:
                return {
                    "video_url": video_url,
                    "video_id": video_id,
                    "status": "failed",
                    "error": data.get("error", {}),
                    "fetched_at": __import__("datetime").datetime.utcnow().isoformat(),
                }
        else:
            return {
                "video_url": video_url,
                "video_id": video_id,
                "status": "failed",
                "error": {"code": result.returncode, "message": result.stderr},
                "fetched_at": __import__("datetime").datetime.utcnow().isoformat(),
            }
    except Exception as exc:  # noqa: BLE001
        return {
            "video_url": video_url,
            "video_id": video_id,
            "status": "error",
            "error": str(exc),
            "fetched_at": __import__("datetime").datetime.utcnow().isoformat(),
        }


def fetch_all_transcripts(output_dir: Path = TRANSCRIPT_DIR) -> list[dict[str, Any]]:
    """Fetch transcripts for all registered YouTube strategy sources."""
    results: list[dict[str, Any]] = []
    for source in YOUTUBE_STRATEGY_SOURCES:
        print(f"Fetching: {source.name} ({source.url})")
        result = fetch_transcript(source.url, output_dir)
        result["source_name"] = source.name
        result["player"] = source.player
        result["era"] = source.era
        results.append(result)
        status = result["status"]
        print(f"  -> {status}")
    return results


def summarize_transcripts(output_dir: Path = TRANSCRIPT_DIR) -> dict[str, Any]:
    """Summarize all fetched transcripts."""
    output_dir = Path(output_dir)
    summary: dict[str, Any] = {
        "total": 0,
        "successful": 0,
        "failed": 0,
        "transcripts": [],
    }

    for json_file in sorted(output_dir.glob("*.json")):
        data = json.loads(json_file.read_text(encoding="utf-8"))
        summary["total"] += 1
        if data["status"] == "success":
            summary["successful"] += 1
        else:
            summary["failed"] += 1
        summary["transcripts"].append(
            {
                "source_name": data.get("source_name", data["video_id"]),
                "video_id": data["video_id"],
                "player": data.get("player"),
                "era": data.get("era"),
                "status": data["status"],
                "transcript_length": len(data.get("transcript", "")),
            }
        )

    return summary


__all__ = ["fetch_transcript", "fetch_all_transcripts", "summarize_transcripts"]
