"""Load document metadata (from the manifest) so each file keeps its id, date and access level."""
import json
from pathlib import Path

REQUIRED = ("document_id", "title", "type", "format", "date", "tenant_id", "access_level", "path")


def load_manifest(path: str = "datasets/raw/manifest.json") -> list[dict]:
    docs = json.loads(Path(path).read_text())
    for d in docs:
        missing = [k for k in REQUIRED if k not in d]
        if missing:
            raise ValueError(f"{d.get('document_id')}: manifest entry missing {missing}")
    return docs
