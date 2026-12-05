"""
Post-processing utilities for cleaning raw Qiskit measurement counts.
"""

from collections import defaultdict


def clean_counts(raw_counts: dict) -> dict:
    """
    Strip the register-separator suffix Qiskit appends to multi-register
    bitstring keys (e.g. "0000 0" -> "0000"), collapsing duplicate keys by
    summing their shot counts.
    """
    cleaned = defaultdict(int)
    for key, value in raw_counts.items():
        cleaned_key = key.split()[0]
        cleaned[cleaned_key] += value
    return dict(cleaned)
