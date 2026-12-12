"""A multiplicative rate table: base rate x relativities, plus a constant loading."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .factors import age_band

# Order in which factors are applied and reported. ``breed`` is the credibility-blended
# relativity within the breed group; the incumbent tariff has no such factor.
FACTOR_ORDER = ("species", "breed_group", "breed", "age_band", "region", "excess")

CSV_HEADER = "factor,level,frequency_relativity,severity_relativity,relativity"


@dataclass(frozen=True)
class Quote:
    """The price of one policy-year, with the relativity behind every factor."""

    base_rate: float
    factors: tuple[tuple[str, str, float], ...]
    pure_premium: float
    loading: float
    premium: float

    def format_line(self) -> str:
        parts = [f"base {self.base_rate:.2f}"]
        parts += [f"{name} {rel:.3f}" for name, _level, rel in self.factors]
        parts.append(f"loading {1 + self.loading:.2f}")
        return " x ".join(parts) + f" = {self.premium:.2f}"


@dataclass
class Tariff:
    """Pure premium per policy-year = ``base_rate`` x product of level relativities.

    ``relativities[factor][level]`` is the combined (frequency x severity) relativity of a
    level against the base level of that factor. ``frequency`` and ``severity`` optionally
    keep the two components for reporting. ``loading`` is the constant expense and profit
    margin: the premium is the pure premium times ``1 + loading``.
    """

    name: str
    base_rate: float
    relativities: dict[str, dict[str, float]]
    breeds: dict[str, dict[str, str]]
    loading: float = 0.30
    frequency: dict[str, dict[str, float]] = field(default_factory=dict)
    severity: dict[str, dict[str, float]] = field(default_factory=dict)
    credibility: list[dict[str, Any]] = field(default_factory=list)

    # ---- pricing -------------------------------------------------------------------------

    def _factors_in_use(self) -> list[str]:
        return [f for f in FACTOR_ORDER if f in self.relativities]

    def _lookup(self, factor: str, level: str) -> float:
        table = self.relativities[factor]
        if level in table:
            return table[level]
        if factor == "breed":
            return 1.0  # a breed with no experience is priced at its group
        raise ValueError(f"{self.name} tariff has no level {level!r} for factor {factor!r}")

    def _complete(self, policy: Mapping[str, Any]) -> dict[str, str]:
        """Return the policy's factor levels as strings, deriving species, group and band."""
        out = {k: str(v) for k, v in policy.items() if k in FACTOR_ORDER}
        info = self.breeds.get(out.get("breed", ""))
        if info is not None:
            for field_name, target in (("species", "species"), ("group", "breed_group")):
                if target in out and out[target] != info[field_name]:
                    raise ValueError(
                        f"{out['breed']} is {info[field_name]} for {target}, not {out[target]!r}"
                    )
                out[target] = info[field_name]
        if "age_band" not in out and "age" in policy:
            out["age_band"] = age_band(int(policy["age"]))
        needed = [f for f in self._factors_in_use() if f != "breed"]
        missing = [f for f in needed if f not in out]
        if missing:
            raise ValueError(f"policy is missing {', '.join(missing)}")
        return out

    def price(self, policy: Mapping[str, Any], exposure: float = 1.0) -> Quote:
        """Price one policy. ``policy`` needs breed (or species and breed_group), age or
        age_band, region and excess."""
        levels = self._complete(policy)
        steps: list[tuple[str, str, float]] = []
        pure = self.base_rate
        for factor in self._factors_in_use():
            if factor == "breed" and "breed" not in levels:
                continue
            rel = self._lookup(factor, levels[factor])
            steps.append((factor, levels[factor], rel))
            pure *= rel
        pure *= exposure
        return Quote(
            base_rate=self.base_rate,
            factors=tuple(steps),
            pure_premium=pure,
            loading=self.loading,
            premium=round(pure * (1.0 + self.loading), 2),
        )

    def pure_premium_rate(self, df: pd.DataFrame) -> np.ndarray:
        """Pure premium per policy-year for every row of ``df`` (vectorised)."""
        rate = np.full(len(df), self.base_rate, dtype=float)
        for factor in self._factors_in_use():
            if factor not in df.columns:
                raise ValueError(f"data has no {factor!r} column")
            table = self.relativities[factor]
            mapped = df[factor].astype(str).map(table)
            if factor == "breed":
                mapped = mapped.fillna(1.0)
            if mapped.isna().any():
                bad = sorted(set(df[factor].astype(str)[mapped.isna()]))
                raise ValueError(f"{self.name} tariff has no {factor} level(s) {bad}")
            rate *= mapped.to_numpy(dtype=float)
        return rate

    # ---- persistence ---------------------------------------------------------------------

    def to_rate_table_csv(self) -> str:
        """Deterministic CSV of the base rate and every level relativity."""
        lines = [CSV_HEADER, f"base_rate,all_base_levels,,,{self.base_rate:.6f}"]
        for factor in self._factors_in_use():
            for level, rel in self.relativities[factor].items():
                freq = self.frequency.get(factor, {}).get(level)
                sev = self.severity.get(factor, {}).get(level)
                freq_txt = "" if freq is None else f"{freq:.6f}"
                sev_txt = "" if sev is None else f"{sev:.6f}"
                lines.append(f"{factor},{level},{freq_txt},{sev_txt},{rel:.6f}")
        return "\n".join(lines) + "\n"

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "base_rate": self.base_rate,
            "loading": self.loading,
            "relativities": self.relativities,
            "frequency": self.frequency,
            "severity": self.severity,
            "breeds": self.breeds,
            "credibility": self.credibility,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> Tariff:
        return cls(
            name=data["name"],
            base_rate=float(data["base_rate"]),
            relativities=data["relativities"],
            breeds=data["breeds"],
            loading=float(data["loading"]),
            frequency=data.get("frequency", {}),
            severity=data.get("severity", {}),
            credibility=data.get("credibility", []),
        )

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> Tariff:
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
