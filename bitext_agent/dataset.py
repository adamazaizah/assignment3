"""Loads the Bitext customer-service tagged training dataset.

The dataset is fetched from the Hugging Face hub on first use and cached
locally as a CSV inside ``state/`` so subsequent runs are instant and offline.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import io
import urllib.request

import pandas as pd

from .config import settings

_CACHE_PATH = settings.data_dir / "bitext_customer_support.csv"
_HF_DATASET = "bitext/Bitext-customer-support-llm-chatbot-training-dataset"

# Direct CSV URLs on the Hugging Face resolve endpoint. We try them in order
# so we don't depend on the `datasets` / `hf_xet` stack (which has known
# byte-range bugs on some Windows setups).
_DIRECT_CSV_URLS = (
    "https://huggingface.co/datasets/bitext/"
    "Bitext-customer-support-llm-chatbot-training-dataset/resolve/main/"
    "Bitext_Sample_Customer_Support_Training_Dataset_27K_responses-v11.csv",
    "https://huggingface.co/datasets/bitext/"
    "Bitext-customer-support-llm-chatbot-training-dataset/resolve/main/"
    "bitext-customer-support-llm-chatbot-training-dataset.csv",
    "https://huggingface.co/datasets/bitext/"
    "Bitext-customer-support-llm-chatbot-training-dataset/resolve/main/"
    "Bitext_Sample_Customer_Service_Training_Dataset.csv",
)


def _try_direct_download() -> pd.DataFrame | None:
    """Try to fetch the dataset CSV directly from Hugging Face (no hf_xet)."""
    for url in _DIRECT_CSV_URLS:
        try:
            req = urllib.request.Request(
                url, headers={"User-Agent": "bitext-agent/1.0"}
            )
            with urllib.request.urlopen(req, timeout=120) as resp:
                raw = resp.read()
            df = pd.read_csv(io.BytesIO(raw))
            _CACHE_PATH.write_bytes(raw)
            return df
        except Exception as exc:  # noqa: BLE001
            print(f"[dataset] direct download from {url} failed: {exc}")
    return None


def _try_hf_hub_download() -> pd.DataFrame | None:
    """Use huggingface_hub to download the CSV (handles LFS + auto-discovers filename)."""
    try:
        from huggingface_hub import HfApi, hf_hub_download  # type: ignore
    except ImportError:
        return None
    try:
        files = HfApi().list_repo_files(_HF_DATASET, repo_type="dataset")
        csv_files = [f for f in files if f.lower().endswith(".csv")]
        if not csv_files:
            print("[dataset] no CSV files found in repo")
            return None
        # Prefer the largest / canonical one (the 27K responses file).
        csv_files.sort(key=lambda f: ("27K" not in f, len(f)))
        for fname in csv_files:
            try:
                local = hf_hub_download(
                    repo_id=_HF_DATASET,
                    filename=fname,
                    repo_type="dataset",
                )
                df = pd.read_csv(local)
                _CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
                df.to_csv(_CACHE_PATH, index=False)
                return df
            except Exception as exc:  # noqa: BLE001
                print(f"[dataset] hf_hub_download({fname}) failed: {exc}")
        return None
    except Exception as exc:  # noqa: BLE001
        print(f"[dataset] huggingface_hub download failed: {exc}")
        return None


def _try_datasets_lib() -> pd.DataFrame | None:
    """Fallback: use the `datasets` library (may hit hf_xet on some setups)."""
    try:
        from datasets import load_dataset  # type: ignore
    except ImportError:
        return None
    try:
        ds = load_dataset(_HF_DATASET, split="train")
        df = ds.to_pandas()
        df.to_csv(_CACHE_PATH, index=False)
        return df
    except Exception as exc:  # noqa: BLE001
        print(f"[dataset] `datasets` library download failed: {exc}")
        return None


def _download() -> pd.DataFrame:
    """Download the dataset from Hugging Face and cache it locally."""
    df = _try_direct_download()
    if df is None:
        df = _try_hf_hub_download()
    if df is None:
        df = _try_datasets_lib()
    if df is None:
        raise RuntimeError(
            "Could not download the Bitext dataset from Hugging Face. "
            "Check your network/proxy, or manually place the CSV at "
            f"{_CACHE_PATH}."
        )
    return df


@lru_cache(maxsize=1)
def load_dataset_df(path: Path | None = None) -> pd.DataFrame:
    """Return the Bitext dataset as a normalised pandas ``DataFrame``.

    Columns: ``flags``, ``instruction``, ``category``, ``intent``, ``response``.
    ``category`` and ``intent`` are upper-cased for consistent filtering.
    """
    csv_path = path or _CACHE_PATH
    if csv_path.exists():
        df = pd.read_csv(csv_path)
    else:
        df = _download()

    df = df.rename(columns={c: c.strip() for c in df.columns})
    if "category" in df.columns:
        df["category"] = df["category"].astype(str).str.upper().str.strip()
    if "intent" in df.columns:
        df["intent"] = df["intent"].astype(str).str.lower().str.strip()
    return df
