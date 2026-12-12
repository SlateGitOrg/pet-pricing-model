"""Design matrices for categorical rating factors.

The base level of a factor is the level with the most exposure (ties go to the first level in
the factor's natural order), so the intercept describes the biggest cell of the book. Column
order is stable: intercept, then each factor in the order given, then its non-base levels in
natural order. Natural order is the order of ``AGE_BANDS`` for age and numeric for excess,
otherwise alphabetical.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .factors import AGE_BANDS


def _natural_order(factor: str, levels: set[str]) -> list[str]:
    if factor == "age_band":
        known = [a for a in AGE_BANDS if a in levels]
        return known + sorted(levels - set(known))
    if all(level.lstrip("-").isdigit() for level in levels):
        return sorted(levels, key=int)
    return sorted(levels)


def _as_text(series: pd.Series) -> pd.Series:
    return series.astype(str)


@dataclass(frozen=True)
class Design:
    """Level dictionary plus the column layout of the design matrix."""

    factors: tuple[str, ...]
    levels: dict[str, tuple[str, ...]]  # natural order, base level included
    base: dict[str, str]

    @classmethod
    def from_data(cls, df: pd.DataFrame, factors: tuple[str, ...], exposure: str = "exposure"):
        levels: dict[str, tuple[str, ...]] = {}
        base: dict[str, str] = {}
        for factor in factors:
            col = _as_text(df[factor])
            ordered = _natural_order(factor, set(col))
            totals = df[exposure].groupby(col).sum()
            best = max(ordered, key=lambda lvl: (float(totals[lvl]), -ordered.index(lvl)))
            levels[factor] = tuple(ordered)
            base[factor] = best
        return cls(tuple(factors), levels, base)

    @property
    def columns(self) -> list[tuple[str, str]]:
        """``(factor, level)`` for each non-intercept column, in matrix order."""
        return [(f, lvl) for f in self.factors for lvl in self.levels[f] if lvl != self.base[f]]

    @property
    def column_names(self) -> list[str]:
        return ["intercept"] + [f"{f}={lvl}" for f, lvl in self.columns]

    def transform(self, df: pd.DataFrame, intercept: bool = True) -> np.ndarray:
        """Dense 0/1 design matrix for ``df``. Unseen levels raise ``ValueError``."""
        n = len(df)
        blocks = [np.ones((n, 1))] if intercept else []
        for factor in self.factors:
            col = _as_text(df[factor]).to_numpy()
            unknown = sorted(set(col) - set(self.levels[factor]))
            if unknown:
                raise ValueError(f"unseen level(s) for {factor}: {unknown}")
            for lvl in self.levels[factor]:
                if lvl != self.base[factor]:
                    blocks.append((col == lvl).astype(float).reshape(-1, 1))
        return np.hstack(blocks) if blocks else np.empty((n, 0))

    def level_table(self, coef: np.ndarray, se: np.ndarray | None = None) -> pd.DataFrame:
        """Report ``coef`` (intercept first) as one row per factor level with relativity."""
        coef = np.asarray(coef, dtype=float)
        if coef.shape[0] != len(self.columns) + 1:
            raise ValueError("coefficient vector does not match the design")
        rows = []
        index = 1
        for factor in self.factors:
            for lvl in self.levels[factor]:
                if lvl == self.base[factor]:
                    rows.append((factor, lvl, 0.0, 0.0 if se is not None else None))
                else:
                    rows.append((factor, lvl, coef[index], None if se is None else se[index]))
                    index += 1
        table = pd.DataFrame(rows, columns=["factor", "level", "coefficient", "std_error"])
        table["relativity"] = np.exp(table["coefficient"])
        return table
