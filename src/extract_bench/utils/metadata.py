"""Resolve optional directories recorded with an inference run."""

import json
import logging
from pathlib import Path

logger = logging.getLogger(__name__)


def metadata_directory(metadata_path: Path, key: str) -> Path | None:
    """A run copied to another machine can reference directories that no longer exist."""
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        logger.warning("Cannot read %s: %s", metadata_path, exc)
        return None
    value = metadata.get(key) if isinstance(metadata, dict) else None
    if not isinstance(value, str) or len(value) == 0:
        return None
    candidate = Path(value)
    return candidate if candidate.is_dir() else None
