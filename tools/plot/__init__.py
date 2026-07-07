"""DRTAD PGO plotting utilities for paper figures.

Each figure from PLAN.md Section 3.2 lives in its own module.
Import from here or call plot_all.main() to generate everything.
"""

from .plot_source_dg import plot_source_dg_bars
from .plot_ablation import plot_ablation_waterfall
from .plot_per_class import plot_per_class_radar
from .plot_training import plot_training_curves

__all__ = [
    "plot_source_dg_bars",
    "plot_ablation_waterfall",
    "plot_per_class_radar",
    "plot_training_curves",
]
