"""Recording, metrics and plots of Arena runs."""

import polars as pl

pl.Config.set_engine_affinity("in-memory")
