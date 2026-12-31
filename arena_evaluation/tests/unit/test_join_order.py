from __future__ import annotations

import polars as pl

import arena_evaluation  # noqa: F401 (the package sets the engine)


def test_lazy_joins_keep_the_order_of_their_left_table() -> None:
    left = pl.LazyFrame({"key": [i % 97 for i in range(50_000)], "row": range(50_000)})
    right = pl.LazyFrame({"key": range(97), "value": range(97)})

    for how in ("left", "inner", "semi"):
        joined = left.join(right, on="key", how=how).collect()

        assert joined["row"].is_sorted(), how
