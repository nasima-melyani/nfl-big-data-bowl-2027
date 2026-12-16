"""Reading the competition files.

The game tracking files hold 22.65 million rows in total, so they are never loaded
whole: read_tracking filters each chunk down to the plays the caller asked for.
"""
import os
import time
from collections.abc import Callable, Iterator

import pandas as pd

from config.config import CHUNK_ROWS, PROGRESS_EVERY_CHUNKS, SEASONS, TRACKING_COLUMNS


def discover_root(explicit: str | None = None) -> str:
    """Locate the folder holding the competition CSV files.

    Args:
        explicit: Folder given by the caller; if None, /kaggle/input is searched.

    Returns:
        Path of the folder containing combine_results.csv.

    Raises:
        FileNotFoundError: If no folder contains that file.
    """
    if explicit:
        return explicit
    for candidate in ("data", "."):
        if os.path.exists(os.path.join(candidate, "combine_results.csv")):
            return candidate
    for dirpath, _, files in os.walk("/kaggle/input"):
        if "combine_results.csv" in files:
            return dirpath
    raise FileNotFoundError("combine_results.csv not found; set NFL_DATA_ROOT")


def read_table(root: str, name: str) -> pd.DataFrame:
    """Read one competition table.

    Args:
        root: Data folder.
        name: File name without the .csv extension.

    Returns:
        The table as a DataFrame.
    """
    return pd.read_csv(os.path.join(root, f"{name}.csv"), low_memory=False)


def read_tracking(root: str, keep: Callable[[pd.DataFrame], pd.DataFrame],
                  seasons: tuple[int, ...] = SEASONS,
                  log: Callable[[str], None] = print) -> pd.DataFrame:
    """Read the game tracking files in chunks, keeping only what the caller wants.

    Args:
        root: Data folder.
        keep: Function applied to each chunk, returning the rows to retain.
        seasons: Seasons to read.
        log: Where progress lines go.

    Returns:
        The concatenation of every retained chunk.
    """
    frames: list[pd.DataFrame] = []
    for season in seasons:
        path = os.path.join(root, f"game_tracking_{season}.csv")
        if not os.path.exists(path):
            log(f"  tracking {season}: file absent, skipped")
            continue
        available = [c for c in TRACKING_COLUMNS if c in pd.read_csv(path, nrows=1).columns]
        start, read, kept = time.perf_counter(), 0, 0
        for i, chunk in enumerate(pd.read_csv(path, usecols=available, chunksize=CHUNK_ROWS)):
            read += len(chunk)
            selected = keep(chunk)
            if len(selected):
                frames.append(selected)
                kept += len(selected)
            if i and i % PROGRESS_EVERY_CHUNKS == 0:
                log(f"    {season}: {read:,} read, {kept:,} kept, {time.perf_counter() - start:.0f} s")
        log(f"  tracking {season}: {read:,} read, {kept:,} kept in {time.perf_counter() - start:.0f} s")
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def iter_tracking_chunks(root: str, season: int) -> Iterator[pd.DataFrame]:
    """Yield the chunks of one season's tracking file.

    Args:
        root: Data folder.
        season: Season to read.

    Yields:
        Successive chunks of CHUNK_ROWS rows.
    """
    path = os.path.join(root, f"game_tracking_{season}.csv")
    available = [c for c in TRACKING_COLUMNS if c in pd.read_csv(path, nrows=1).columns]
    yield from pd.read_csv(path, usecols=available, chunksize=CHUNK_ROWS)
