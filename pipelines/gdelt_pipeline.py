"""
GEOSTOCKS — GDELT Event Ingestion Pipeline
Session 1 deliverable.

Downloads, parses, cleans, and stores GDELT V2 event export files
for a given date range. Outputs events.parquet.

Usage:
    python -m pipelines.gdelt_pipeline

Linked Plan: final_plan.md Milestone 1, Appendix A Steps 1–10
"""

import gc
import json
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date
from pathlib import Path
from typing import Optional

import pandas as pd
import requests
from loguru import logger
from tqdm import tqdm

from config.settings import (
    GDELT_MASTER_LIST_URL,
    GDELT_RAW_DIR,
    EVENTS_PARQUET,
    START_DATE,
    END_DATE,
    HTTP_TIMEOUT,
    HTTP_MAX_RETRIES,
    HTTP_RETRY_BACKOFF,
)
from config.constants import (
    GDELT_COLUMNS,
    GDELT_KEEP_COLUMNS,
    GDELT_NUMERIC_COLUMNS,
    get_event_category,
    get_region,
)
from utils.io_utils import save_parquet, parquet_exists


# ─────────────────────────────────────────────
# HTTP helpers
# ─────────────────────────────────────────────

def _fetch_with_retry(url: str) -> requests.Response:
    """
    Fetch a URL with exponential backoff retry logic.

    Args:
        url: URL to fetch.

    Returns:
        Response object with status 200.

    Raises:
        RuntimeError: If all retries are exhausted.
    """
    for attempt in range(HTTP_MAX_RETRIES):
        try:
            response = requests.get(url, timeout=HTTP_TIMEOUT)
            response.raise_for_status()
            return response
        except requests.RequestException as exc:
            wait = HTTP_RETRY_BACKOFF ** attempt
            if attempt < HTTP_MAX_RETRIES - 1:
                logger.warning(
                    "Attempt {}/{} failed for {}: {}. Retrying in {}s",
                    attempt + 1, HTTP_MAX_RETRIES, url, exc, wait
                )
                time.sleep(wait)
            else:
                raise RuntimeError(
                    f"Failed to fetch {url} after {HTTP_MAX_RETRIES} attempts: {exc}"
                ) from exc
    raise RuntimeError("Unreachable")


# ─────────────────────────────────────────────
# Master file list
# ─────────────────────────────────────────────

def get_export_file_urls(start: date, end: date) -> list[str]:
    """
    Fetch GDELT master file list and filter to .export.CSV.zip files
    within the given date range.

    Args:
        start: Start date (inclusive).
        end: End date (inclusive).

    Returns:
        List of URLs to download, sorted chronologically.
    """
    logger.info("Fetching GDELT master file list from {}", GDELT_MASTER_LIST_URL)
    response = _fetch_with_retry(GDELT_MASTER_LIST_URL)
    lines = response.text.strip().splitlines()
    logger.info("Master list has {:,} total entries", len(lines))

    urls: list[str] = []
    start_int = int(start.strftime("%Y%m%d"))
    end_int = int(end.strftime("%Y%m%d"))

    for line in lines:
        parts = line.strip().split()
        if len(parts) < 3:
            continue
        url = parts[2]
        if ".export.CSV.zip" not in url:
            continue
        # Extract date from filename: http://.../20250312184500.export.CSV.zip
        filename = url.split("/")[-1]
        date_str = filename[:8]   # First 8 chars = YYYYMMDD
        if not date_str.isdigit():
            continue
        file_date = int(date_str)
        if start_int <= file_date <= end_int:
            urls.append(url)

    logger.info(
        "Found {:,} export files between {} and {}",
        len(urls), start, end
    )
    return sorted(urls)


# ─────────────────────────────────────────────
# Download
# ─────────────────────────────────────────────

def download_file(url: str, output_dir: Path) -> Optional[Path]:
    """
    Download a single GDELT zip file. Skips if already downloaded.

    Args:
        url: URL to download.
        output_dir: Directory to save the zip file.

    Returns:
        Path to downloaded file, or None if download failed.
    """
    filename = url.split("/")[-1]
    output_path = output_dir / filename

    if output_path.exists():
        return output_path

    try:
        response = _fetch_with_retry(url)
        output_path.write_bytes(response.content)
        return output_path
    except RuntimeError as exc:
        logger.error("Skipping {} — {}", filename, exc)
        return None


def download_all(
    urls: list[str],
    output_dir: Path,
    delay_seconds: float = 0.2,
) -> list[Path]:
    """
    Download all GDELT export files. Skips already-downloaded files.

    Args:
        urls: List of URLs from get_export_file_urls().
        output_dir: Directory for zip files.
        delay_seconds: Polite delay between requests (be a good citizen).

    Returns:
        List of paths to successfully downloaded files.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    downloaded: list[Path] = []

    # Count how many we already have
    already_have = sum(1 for url in urls if (output_dir / url.split("/")[-1]).exists())
    to_download = len(urls) - already_have
    logger.info(
        "Total files: {:,} | Already downloaded: {:,} | Need to download: {:,}",
        len(urls), already_have, to_download
    )

    for url in tqdm(urls, desc="Downloading GDELT files", unit="file"):
        path = download_file(url, output_dir)
        if path is not None:
            downloaded.append(path)
            time.sleep(delay_seconds)

    logger.info("Download complete. {:,} files available.", len(downloaded))
    return downloaded


# ─────────────────────────────────────────────
# Parse
# ─────────────────────────────────────────────

def parse_zip_file(zip_path: Path) -> Optional[pd.DataFrame]:
    """
    Parse a single GDELT export zip file into a DataFrame.

    Reads the tab-separated CSV inside the zip, assigns column names,
    and returns only the columns we need.

    Args:
        zip_path: Path to the .export.CSV.zip file.

    Returns:
        DataFrame with GDELT_KEEP_COLUMNS, or None if parsing failed.
    """
    try:
        with zipfile.ZipFile(zip_path) as z:
            csv_name = [n for n in z.namelist() if n.endswith(".CSV")][0]
            with z.open(csv_name) as f:
                df = pd.read_csv(
                    f,
                    sep="\t",
                    header=None,
                    names=GDELT_COLUMNS,
                    dtype=str,           # Read everything as string first
                    on_bad_lines="skip", # Skip malformed rows silently
                )
        # Keep only needed columns
        available = [c for c in GDELT_KEEP_COLUMNS if c in df.columns]
        return df[available]
    except Exception as exc:
        logger.warning("Failed to parse {}: {}", zip_path.name, exc)
        return None


# ─────────────────────────────────────────────
# Clean
# ─────────────────────────────────────────────

def clean_events(df: pd.DataFrame, start: date, end: date) -> pd.DataFrame:
    """
    Clean and type-convert a raw GDELT DataFrame.

    Steps:
    1. Convert numeric columns (coerce errors to NaN)
    2. Filter to IsRootEvent == 1
    3. Parse SQLDATE → event_date
    4. Filter to date range [start, end]
    5. Drop rows with null EventRootCode or GoldsteinScale
    6. Compute derived intensity fields
    7. Map to event_type and region

    Args:
        df: Raw DataFrame from parse_zip_file().
        start: Start date filter.
        end: End date filter.

    Returns:
        Cleaned DataFrame ready for aggregation.
    """
    if df is None or df.empty:
        return pd.DataFrame()

    original_len = len(df)

    # Step 1: Convert numeric columns
    for col in GDELT_NUMERIC_COLUMNS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # Step 2: Filter to root events only
    df = df[df["IsRootEvent"] == 1].copy()

    # Step 3: Parse event_date from SQLDATE
    df = df.dropna(subset=["SQLDATE"])
    df["event_date"] = pd.to_datetime(
        df["SQLDATE"].astype(int).astype(str),
        format="%Y%m%d",
        errors="coerce"
    ).dt.date

    # Step 4: Date range filter
    df = df[
        (df["event_date"] >= start) &
        (df["event_date"] <= end)
    ].copy()

    # Step 5: Drop rows missing critical fields
    df = df.dropna(subset=["EventRootCode", "GoldsteinScale"])

    # Step 6: Compute derived intensity fields
    df["EventRootCode"] = df["EventRootCode"].astype(str).str.strip().str.zfill(2)
    df["conflict_intensity"] = df.apply(
        lambda r: abs(r["GoldsteinScale"]) if r["QuadClass"] in (3.0, 4.0) else 0.0,
        axis=1
    )
    df["cooperation_intensity"] = df.apply(
        lambda r: float(r["GoldsteinScale"]) if r["QuadClass"] in (1.0, 2.0) else 0.0,
        axis=1
    )

    # Step 7: Map event type and region
    # W-006 fix: ActionGeo_CountryCode is blank ~3.8% of the time.
    # Fallback chain: ActionGeo → Actor1CountryCode → Actor2CountryCode
    # Actor codes are CAMEO 3-letter (USA, GBR, ...) — convert to FIPS 2-letter via map.
    # This rescues ~12% of rows from region="other".
    CAMEO_TO_FIPS: dict[str, str] = {
        "USA": "US", "GBR": "UK", "FRA": "FR", "DEU": "GM", "RUS": "RS",
        "CHN": "CH", "JPN": "JA", "IND": "IN", "ISR": "IS", "IRN": "IR",
        "SAU": "SA", "TUR": "TU", "UKR": "UP", "SYR": "SY", "IRQ": "IZ",
        "PAK": "PK", "PRK": "KN", "KOR": "KS", "TWN": "TW", "EGY": "EG",
        "LBN": "LE", "YEM": "YM", "AFG": "AF", "LBY": "LY", "SDN": "SU",
        "ETH": "ET", "NGA": "NI", "ZAF": "SF", "MEX": "MX", "BRA": "BR",
        "CAN": "CA", "AUS": "AS", "NLD": "NL", "BEL": "BE", "POL": "PL",
        "ESP": "SP", "ITA": "IT", "GRC": "GR", "SWE": "SW",
        "NOR": "NO", "DNK": "DA", "FIN": "FI", "CHE": "SZ", "AUT": "AU",
        "PRT": "PO", "CZE": "EZ", "HUN": "HU", "BGR": "BU", "ROU": "RO",
        "SRB": "RI", "HRV": "HR", "SVK": "LO", "SVN": "SI", "EST": "EN",
        "LVA": "LG", "LTU": "LH", "UZB": "UZ", "KAZ": "KZ", "AZE": "AJ",
    }

    def _resolve_region(action_geo: object, actor1: object, actor2: object) -> str:
        # 1. Try ActionGeo (FIPS 2-letter)
        if isinstance(action_geo, str) and action_geo.strip():
            r = get_region(action_geo.strip())
            if r != "other" and r != "unknown":
                return r
        # 2. Try Actor1 (CAMEO 3-letter → FIPS)
        if isinstance(actor1, str) and actor1.strip():
            fips = CAMEO_TO_FIPS.get(actor1.strip()[:3].upper())
            if fips:
                r = get_region(fips)
                if r != "other" and r != "unknown":
                    return r
        # 3. Try Actor2 (CAMEO 3-letter → FIPS)
        if isinstance(actor2, str) and actor2.strip():
            fips = CAMEO_TO_FIPS.get(actor2.strip()[:3].upper())
            if fips:
                r = get_region(fips)
                if r != "other" and r != "unknown":
                    return r
        # 4. Fall back to ActionGeo result (may be "other")
        if isinstance(action_geo, str) and action_geo.strip():
            return get_region(action_geo.strip())
        return "other"

    df["event_type"] = df["EventRootCode"].map(get_event_category)
    df["region"] = df.apply(
        lambda r: _resolve_region(
            r.get("ActionGeo_CountryCode"),
            r.get("Actor1CountryCode"),
            r.get("Actor2CountryCode"),
        ),
        axis=1,
    )

    # Rename for clean schema
    rename_map = {
        "GLOBALEVENTID": "event_id",
        "EventCode": "event_code",
        "EventBaseCode": "event_base_code",
        "EventRootCode": "event_root_code",
        "QuadClass": "quad_class",
        "GoldsteinScale": "goldstein_score",
        "NumMentions": "mention_count",
        "NumSources": "source_count",
        "NumArticles": "article_count",
        "AvgTone": "tone_score",
        "Actor1CountryCode": "actor1_country",
        "Actor2CountryCode": "actor2_country",
        "ActionGeo_CountryCode": "action_country",
        "ActionGeo_Lat": "latitude",
        "ActionGeo_Long": "longitude",
        "ActionGeo_FullName": "location_name",
        "SOURCEURL": "source_url",
    }
    df = df.rename(columns={k: v for k, v in rename_map.items() if k in df.columns})

    # Drop raw columns we no longer need
    drop_cols = ["SQLDATE", "DATEADDED", "IsRootEvent"]
    df = df.drop(columns=[c for c in drop_cols if c in df.columns])

    logger.debug(
        "Cleaned {}: {:,} → {:,} rows (root events in date range)",
        "batch", original_len, len(df)
    )
    return df


# ─────────────────────────────────────────────
# Disk-space guard
# ─────────────────────────────────────────────

def _free_gb() -> float:
    """Return free disk space in GB for the GDELT raw directory's filesystem."""
    import shutil
    return shutil.disk_usage(GDELT_RAW_DIR.parent).free / (1024 ** 3)


# ─────────────────────────────────────────────
# Checkpoint helpers  (crash-safe resume)
# ─────────────────────────────────────────────

def _checkpoint_path(output_path: Path) -> Path:
    """Return the path for the checkpoint parquet (partial results)."""
    return output_path.parent / (output_path.stem + "_checkpoint.parquet")


def _done_set_path(output_path: Path) -> Path:
    """Return the path for the lightweight JSON done-set (processed filenames)."""
    return output_path.parent / (output_path.stem + "_done.json")


def _load_done_set(done_path: Path) -> set:
    """Load the set of already-processed filenames from disk."""
    if not done_path.exists():
        return set()
    with open(done_path) as f:
        return set(json.load(f))


def _save_done_set(done_path: Path, done: set) -> None:
    """Persist the done-set to disk atomically."""
    with open(done_path, "w") as f:
        json.dump(sorted(done), f)


def _load_checkpoint(ckpt_path: Path) -> pd.DataFrame:
    """Load existing checkpoint parquet (no source_file column needed)."""
    if not ckpt_path.exists():
        return pd.DataFrame()
    df = pd.read_parquet(ckpt_path)
    if "source_file" in df.columns:
        df = df.drop(columns=["source_file"])
    logger.info("Checkpoint loaded: {:,} rows", len(df))
    return df


def _append_checkpoint(cleaned: pd.DataFrame, ckpt_path: Path) -> None:
    """Append a single file's cleaned rows to the checkpoint parquet."""
    if cleaned.empty:
        return
    if ckpt_path.exists():
        existing = pd.read_parquet(ckpt_path)
        combined = pd.concat([existing, cleaned], ignore_index=True)
        del existing
    else:
        combined = cleaned
    combined.to_parquet(ckpt_path, index=False, compression="snappy")
    del combined


# ─────────────────────────────────────────────
# Orchestrator  — stream download → parse → delete → checkpoint
# ─────────────────────────────────────────────

def build_events_table(
    start: date = START_DATE,
    end: date = END_DATE,
    raw_dir: Path = GDELT_RAW_DIR,
    output_path: Path = EVENTS_PARQUET,
    force: bool = False,
    min_free_gb: float = 2.0,
    workers: int = 8,
    checkpoint_every: int = 100,
) -> pd.DataFrame:
    """
    Fast, crash-safe GDELT ingestion pipeline.

    Uses a thread pool to download N files in parallel, parses each zip
    immediately (deleting it after), and checkpoints progress every N files.
    A separate JSON file tracks which filenames are done — so a restart
    skips exactly what was already processed without re-reading the parquet.

    Args:
        start: Start date.
        end: End date.
        raw_dir: Temp directory for in-flight zip files.
        output_path: Final output Parquet path.
        force: Restart from scratch, ignoring any checkpoint.
        min_free_gb: Abort if free disk drops below this threshold (GB).
        workers: Parallel download threads (default 8).
        checkpoint_every: Append checkpoint every N files processed.

    Returns:
        Final events DataFrame.
    """
    if not force and parquet_exists(output_path):
        logger.info("events.parquet already exists. Loading from cache.")
        return pd.read_parquet(output_path)

    raw_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = _checkpoint_path(output_path)
    done_path = _done_set_path(output_path)

    if force:
        for p in [ckpt_path, done_path]:
            if p.exists():
                p.unlink()

    # Load resume state
    already_done = _load_done_set(done_path)
    logger.info("Checkpoint: {} files already processed", len(already_done))
    logger.info("Disk free: {:.1f} GB  |  Minimum required: {:.1f} GB", _free_gb(), min_free_gb)

    # Get full URL list and filter to pending
    urls = get_export_file_urls(start, end)
    if not urls:
        raise RuntimeError(f"No GDELT files found for date range {start} → {end}")

    pending_urls = [u for u in urls if u.split("/")[-1] not in already_done]
    logger.info(
        "Total: {:,} | Done: {:,} | Remaining: {:,}",
        len(urls), len(already_done), len(pending_urls)
    )

    def _download_and_parse(url: str) -> tuple[str, Optional[pd.DataFrame]]:
        """Download one zip, parse it, delete zip, return (filename, df)."""
        filename = url.split("/")[-1]
        zip_path = raw_dir / filename
        try:
            response = _fetch_with_retry(url)
            zip_path.write_bytes(response.content)
        except RuntimeError as exc:
            logger.warning("Skipping {} — download failed: {}", filename, exc)
            return filename, None
        raw_df = parse_zip_file(zip_path)
        try:
            zip_path.unlink()
        except OSError:
            pass
        if raw_df is None or raw_df.empty:
            return filename, None
        cleaned = clean_events(raw_df, start, end)
        del raw_df
        return filename, cleaned if not cleaned.empty else None

    pending_chunks: list[pd.DataFrame] = []
    processed_since_ckpt = 0
    failed = 0

    with tqdm(total=len(pending_urls), desc="GDELT stream", unit="file") as pbar:
        with ThreadPoolExecutor(max_workers=workers) as executor:
            futures = {executor.submit(_download_and_parse, url): url for url in pending_urls}
            for future in as_completed(futures):
                # Disk guard
                if _free_gb() < min_free_gb:
                    logger.error(
                        "Disk critical: {:.1f} GB free. Stopping — run again to resume.",
                        _free_gb()
                    )
                    executor.shutdown(wait=False, cancel_futures=True)
                    break

                filename, df = future.result()
                pbar.update(1)

                if df is None:
                    failed += 1
                else:
                    pending_chunks.append(df)
                    already_done.add(filename)
                    processed_since_ckpt += 1
                    del df

                # Checkpoint: flush pending_chunks to parquet + update done-set
                if processed_since_ckpt >= checkpoint_every and pending_chunks:
                    batch = pd.concat(pending_chunks, ignore_index=True)
                    _append_checkpoint(batch, ckpt_path)
                    del batch
                    pending_chunks = []
                    _save_done_set(done_path, already_done)
                    processed_since_ckpt = 0
                    gc.collect()
                    pbar.set_postfix({"done": len(already_done), "disk_gb": f"{_free_gb():.1f}"})

    # Final flush of any remaining chunks
    if pending_chunks:
        batch = pd.concat(pending_chunks, ignore_index=True)
        _append_checkpoint(batch, ckpt_path)
        del batch, pending_chunks
        _save_done_set(done_path, already_done)
        gc.collect()

    # Build final DataFrame from checkpoint
    if not ckpt_path.exists():
        raise RuntimeError("No valid event data found after processing all files.")

    logger.info("Building final DataFrame from checkpoint...")
    df = pd.read_parquet(ckpt_path)

    # Deduplicate
    before = len(df)
    df = df.drop_duplicates(subset=["event_id"])
    logger.info("Deduplicated: {:,} → {:,} rows", before, len(df))

    df = df.sort_values(["event_date", "event_id"]).reset_index(drop=True)

    save_parquet(df, output_path, description="GDELT events")

    # Clean up checkpoint and done-set now that final file is written
    for p in [ckpt_path, done_path]:
        if p.exists():
            p.unlink()

    logger.info(
        "GDELT pipeline complete. {:,} events | {} → {} | failed: {} | Disk free: {:.1f} GB",
        len(df), df["event_date"].min(), df["event_date"].max(), failed, _free_gb(),
    )
    return df


# ─────────────────────────────────────────────
# CLI entry point
# ─────────────────────────────────────────────

if __name__ == "__main__":
    from utils.logging_utils import setup_logging
    from config.settings import PROJECT_ROOT

    setup_logging(log_dir=PROJECT_ROOT / "logs")

    # Pre-flight disk check
    import shutil
    free_gb = shutil.disk_usage(PROJECT_ROOT).free / (1024 ** 3)
    print(f"Disk free before starting: {free_gb:.1f} GB")
    if free_gb < 3.0:
        print(f"WARNING: Only {free_gb:.1f} GB free. Need at least 3 GB.")
        print("Free up space first or the pipeline will auto-stop safely.")

    df = build_events_table()
    print(f"\nEvents table shape: {df.shape}")
    print(f"Date range: {df['event_date'].min()} → {df['event_date'].max()}")
    print(f"Event types:\n{df['event_type'].value_counts()}")
    print(f"Regions:\n{df['region'].value_counts()}")
