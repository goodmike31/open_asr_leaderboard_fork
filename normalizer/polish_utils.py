"""Polish-specific utilities for Open ASR Leaderboard.

This module provides support for evaluating ASR models on Polish datasets,
specifically the BIGOS v2 benchmark.
"""

import re
import unicodedata
from typing import Optional

from datasets import load_dataset, Audio


# Polish diacritics that should be preserved (not removed like in multilingual normalizer)
POLISH_CHARS = set("ąćęłńóśźżĄĆĘŁŃÓŚŹŻ")


class PolishTextNormalizer:
    """Text normalizer for Polish ASR evaluation.

    Unlike the multilingual normalizer which removes diacritics,
    this normalizer preserves Polish-specific characters (ą, ć, ę, etc.)
    which are essential for accurate WER computation in Polish.
    """

    def __init__(self):
        pass

    def __call__(self, s: str) -> str:
        # Lowercase
        s = s.lower()

        # Remove content in brackets/parentheses (annotations)
        s = re.sub(r"[<\[][^>\]]*[>\]]", "", s)
        s = re.sub(r"\(([^)]+?)\)", "", s)

        # Remove punctuation but keep Polish diacritics
        s = self._remove_punctuation(s)

        # Normalize whitespace
        s = re.sub(r"\s+", " ", s).strip()

        return s

    def _remove_punctuation(self, s: str) -> str:
        """Remove punctuation while preserving Polish characters."""
        result = []
        for char in s:
            if char in POLISH_CHARS or char.isalnum() or char.isspace():
                result.append(char)
            elif unicodedata.category(char)[0] in "MSP":
                result.append(" ")
        return "".join(result)


# Singleton instance
polish_normalizer = PolishTextNormalizer()


def get_text_column(sample: dict) -> str:
    """Extract text from a sample, handling various column names."""
    # BIGOS v2 uses 'ref_orig'
    if "ref_orig" in sample:
        return sample["ref_orig"]
    # Standard columns
    if "text" in sample:
        return sample["text"]
    if "sentence" in sample:
        return sample["sentence"]
    if "transcription" in sample:
        return sample["transcription"]
    if "transcript" in sample:
        return sample["transcript"]

    raise ValueError(f"No text column found. Available: {list(sample.keys())}")


def get_duration(sample: dict) -> float:
    """Extract duration from a sample, handling various column names."""
    # BIGOS v2 uses 'audio_duration_seconds'
    if "audio_duration_seconds" in sample:
        return float(sample["audio_duration_seconds"])
    if "duration" in sample:
        return float(sample["duration"])
    # Calculate from audio if available
    if "audio" in sample and "array" in sample["audio"]:
        sr = sample["audio"].get("sampling_rate", 16000)
        return len(sample["audio"]["array"]) / sr
    return 0.0


def get_file_name(sample: dict) -> str:
    """Extract file name from a sample, handling various column names."""
    # BIGOS v2 uses 'audioname'
    if "audioname" in sample:
        return sample["audioname"]
    if "file_name" in sample:
        return sample["file_name"]
    if "path" in sample:
        return sample["path"]
    if "id" in sample:
        return str(sample["id"])
    return "unknown"


def load_bigos_dataset(
    config: str = "all",
    split: str = "test",
    streaming: bool = True,
    max_samples: Optional[int] = None,
):
    """Load BIGOS v2 dataset with standard format.

    Args:
        config: Dataset config (subset) - "all" for full dataset
        split: Dataset split ("validation" for dev, "test" for test)
        streaming: Whether to stream the dataset
        max_samples: Limit number of samples (for testing)

    Returns:
        Dataset with standardized columns
    """
    # Map common split names
    split_map = {"dev": "validation", "val": "validation"}
    split = split_map.get(split, split)

    dataset = load_dataset(
        "amu-cai/pl-asr-bigos-v2",
        config,
        split=split,
        streaming=streaming,
    )

    # Resample to 16kHz
    dataset = dataset.cast_column("audio", Audio(sampling_rate=16000))

    if max_samples and not streaming:
        dataset = dataset.select(range(min(max_samples, len(dataset))))
    elif max_samples and streaming:
        dataset = dataset.take(max_samples)

    return dataset


# Available BIGOS v2 subsets
BIGOS_SUBSETS = [
    "pjatk-clarin_mobile-15",
    "pjatk-clarin_studio-15",
    "fair-mls-20",
    "mailabs-corpus_librivox-19",
    "mozilla-common_voice_15-23",
    "pwr-azon_read-20",
    "pwr-azon_spont-20",
    "pwr-maleset-unk",
    "pwr-shortwords-unk",
    "pwr-viu-unk",
    "google-fleurs-22",
    "polyai-minds14-21",
    "all",
]
