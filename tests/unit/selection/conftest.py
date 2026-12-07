"""One thread for scikit-learn on the tiny synthetic data (OpenMP start-up costs more than the
work: a k-means step of 240 rows takes 30 ms on 16 threads)."""

from __future__ import annotations

import pytest
from threadpoolctl import threadpool_limits


@pytest.fixture(autouse=True)
def single_thread():
    with threadpool_limits(limits=1):
        yield
