import numpy as np
import pandas as pd
from typing import Iterator


class WalkForwardSplit:
    """Time-series walk-forward splitter with no data leakage.

    Yields strictly ordered (train_idx, test_idx) pairs where test always
    follows train chronologically and there is no overlap.
    """

    def __init__(self, n_splits: int = 5, train_window: int | None = None,
                 test_window: int = 63, gap: int = 0):
        self.n_splits = n_splits
        self.train_window = train_window   # None = expanding window
        self.test_window = test_window
        self.gap = gap                     # days gap between train end and test start

    def split(self, X: pd.DataFrame | np.ndarray) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        n = len(X)
        total_test = self.n_splits * self.test_window
        total_gap = self.n_splits * self.gap

        if n < total_test + total_gap + self.test_window:
            raise ValueError(f"Not enough data ({n} rows) for {self.n_splits} splits.")

        for i in range(self.n_splits):
            test_end = n - (self.n_splits - i - 1) * (self.test_window + self.gap)
            test_start = test_end - self.test_window
            train_end = test_start - self.gap

            if self.train_window is None:
                train_start = 0
            else:
                train_start = max(0, train_end - self.train_window)

            if train_end <= train_start:
                continue

            yield (np.arange(train_start, train_end),
                   np.arange(test_start, test_end))
