"""Dataset loading, preprocessing and windowing (see docs/data_statement.md)."""

from .windows import WindowedAAD, build_windowed_dataset, windows_for_trial

__all__ = ["WindowedAAD", "build_windowed_dataset", "windows_for_trial"]
