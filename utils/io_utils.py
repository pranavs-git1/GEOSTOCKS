"""
GEOSTOCKS — I/O Utilities
Parquet read/write helpers with logging and error handling.
"""

from pathlib import Path
import pandas as pd
from loguru import logger


def save_parquet(df: pd.DataFrame, path: Path, description: str = "") -> None:
    """
    Save a DataFrame to Parquet with logging.

    Args:
        df: DataFrame to save.
        path: Output file path.
        description: Human-readable label for log messages.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False, engine="pyarrow")
    size_mb = path.stat().st_size / (1024 * 1024)
    logger.info(
        "Saved {} rows to {} ({:.2f} MB){}",
        len(df), path.name, size_mb,
        f" — {description}" if description else ""
    )


def load_parquet(path: Path, description: str = "") -> pd.DataFrame:
    """
    Load a Parquet file with logging and existence check.

    Args:
        path: Path to the Parquet file.
        description: Human-readable label for log messages.

    Returns:
        Loaded DataFrame.

    Raises:
        FileNotFoundError: If the file does not exist.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Parquet file not found: {path}. "
            "Run the pipeline for this data source first."
        )
    df = pd.read_parquet(path, engine="pyarrow")
    logger.info(
        "Loaded {} rows from {}{}",
        len(df), path.name,
        f" — {description}" if description else ""
    )
    return df


def parquet_exists(path: Path) -> bool:
    """Check if a Parquet output file already exists."""
    return Path(path).exists()
