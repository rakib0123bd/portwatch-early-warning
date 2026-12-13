"""Download the public BTS snapshot used by PortWatch.

Fetches three public-domain tables from the U.S. DOT Bureau of Transportation
Statistics open-data portal (data.bts.gov, a Socrata portal) and stores the raw
CSV responses unchanged under ``data/public/raw/`` together with a manifest
(URL, dataset id, retrieval timestamp, SHA-256, row count).

The request carries a generic User-Agent and no personal details.

Usage:
    python scripts/fetch_bts_data.py
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
from pathlib import Path

import requests

PORTAL = "https://data.bts.gov"
USER_AGENT = "portwatch-early-warning/0.1 (open-source research prototype)"

# dataset id -> (local file name, order-by column)
DATASETS: dict[str, tuple[str, str]] = {
    "rd72-aq8r": ("bts_monthly_teu_rd72-aq8r.csv", ":id"),
    "iahn-a7j4": ("bts_teu_select_ports_iahn-a7j4.csv", "unnamed_column"),
    "nfsh-p62e": ("bts_container_vessel_dwell_nfsh-p62e.csv", "month_year"),
}

RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "public" / "raw"


def fetch(dataset_id: str, order: str) -> tuple[str, bytes, dict]:
    """Return (url, csv bytes, metadata dict) for one Socrata dataset."""
    url = f"{PORTAL}/resource/{dataset_id}.csv?$limit=50000&$order={order}"
    headers = {"User-Agent": USER_AGENT}
    resp = requests.get(url, headers=headers, timeout=60)
    resp.raise_for_status()
    meta = requests.get(f"{PORTAL}/api/views/{dataset_id}.json", headers=headers, timeout=60)
    meta.raise_for_status()
    return url, resp.content, meta.json()


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    manifest = {
        "portal": PORTAL,
        "retrieved_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "datasets": [],
    }
    for dataset_id, (filename, order) in DATASETS.items():
        url, content, meta = fetch(dataset_id, order)
        (RAW_DIR / filename).write_bytes(content)
        n_rows = max(content.decode("utf-8").strip().count("\n"), 0)
        manifest["datasets"].append(
            {
                "dataset_id": dataset_id,
                "name": meta.get("name"),
                "url": url,
                "landing_page": f"{PORTAL}/d/{dataset_id}",
                "attribution": meta.get("attribution"),
                "license": (meta.get("license") or {}).get("name"),
                "file": f"raw/{filename}",
                "rows": n_rows,
                "sha256": hashlib.sha256(content).hexdigest(),
            }
        )
        print(f"{dataset_id}: {n_rows} rows -> {filename}")
    (RAW_DIR.parent / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print("manifest written")


if __name__ == "__main__":
    main()
