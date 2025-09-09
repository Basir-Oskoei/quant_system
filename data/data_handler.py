from __future__ import annotations
import os
from typing import List
import pandas as pd
from utils.helpers import get_logger, ensure_dir

class DataHandler:
    """
    Robust yfinance loader & cache:
    - Handles MultiIndex/flat columns
    - Uses Adj Close > Close
    - Reads old caches even if 'Date' header is missing
    - Can force refresh to overwrite bad caches
    """
    def __init__(self, symbols: List[str], start: str, end: str,
                 data_dir: str="data_store", force_refresh: bool=False):
        self.symbols = symbols
        self.start = start
        self.end = end
        self.data_dir = data_dir
        self.force_refresh = force_refresh
        ensure_dir(self.data_dir)
        self.log = get_logger(self.__class__.__name__)

    def _cache_path(self, sym: str) -> str:
        return os.path.join(self.data_dir, f"{sym}_{self.start}_{self.end}.csv")

    def _read_cached(self, path: str, sym: str) -> pd.Series:
        # Try normal read (expects 'Date' header)
        try:
            df = pd.read_csv(path, parse_dates=["Date"], index_col="Date")
        except Exception:
            # Fallback: read first column as index (no 'Date' header)
            df = pd.read_csv(path, index_col=0, parse_dates=True)
        # If the cached file already has a single column named sym, use it
        if sym in df.columns and df.shape[1] == 1:
            return df[sym].rename(sym)
        # Otherwise try to extract a close-like column
        for col in ("Adj Close", "Close", sym):
            if col in df.columns:
                return df[col].rename(sym)
        # If it's a MultiIndex (rare in cache), collapse it
        if isinstance(df.columns, pd.MultiIndex):
            if "Adj Close" in df.columns.get_level_values(0):
                s = df["Adj Close"].iloc[:, 0]
                return s.rename(sym)
            if "Close" in df.columns.get_level_values(0):
                s = df["Close"].iloc[:, 0]
                return s.rename(sym)
        raise ValueError(f"Cached file missing close column for {sym}: {path}")

    def _extract_close_from_download(self, df: pd.DataFrame, sym: str) -> pd.Series:
        if isinstance(df.columns, pd.MultiIndex):
            lvl0 = df.columns.get_level_values(0)
            if "Adj Close" in lvl0:
                sub = df["Adj Close"]
                s = sub[sym] if sym in sub.columns else sub.iloc[:, 0]
                return s.rename(sym)
            if "Close" in lvl0:
                sub = df["Close"]
                s = sub[sym] if sym in sub.columns else sub.iloc[:, 0]
                return s.rename(sym)
        for col in ("Adj Close", "Close"):
            if col in df.columns:
                return df[col].rename(sym)
        if sym in df.columns:
            return df[sym].rename(sym)
        raise ValueError("Could not locate Close/Adj Close in download")

    def get_data(self) -> pd.DataFrame:
        frames = []
        for sym in self.symbols:
            path = self._cache_path(sym)
            use_cache = os.path.exists(path) and not self.force_refresh
            if use_cache:
                try:
                    s = self._read_cached(path, sym)
                    frames.append(s.to_frame())
                    continue
                except Exception as e:
                    self.log.warning(f"Cache read failed for {sym}: {e}. Redownloading.")

            # Download fresh
            import yfinance as yf
            df = yf.download(
                sym, start=self.start, end=self.end,
                auto_adjust=True, group_by="column", progress=False
            )
            if df is None or df.empty:
                self.log.error(f"No data for {sym}")
                continue
            s = self._extract_close_from_download(df, sym)
            s.to_frame(sym).to_csv(path, index_label="Date")
            frames.append(s.to_frame())

        if not frames:
            raise RuntimeError("No data loaded for any symbols.")
        prices = pd.concat(frames, axis=1).sort_index().ffill().dropna(how="all")
        prices = prices.dropna(axis=1, how="all")
        self.log.info(f"Loaded prices shape={prices.shape} symbols={list(prices.columns)}")
        return prices
