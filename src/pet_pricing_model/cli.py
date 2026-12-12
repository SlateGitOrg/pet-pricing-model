"""Command line interface: simulate, fit, tariff, validate and quote.

All commands read and write a work directory (``--dir``, default ``work``):
``policies.csv``, ``current_tariff.json``, ``new_tariff.json`` and ``rate_table.csv``.
Output is plain fixed-width text, independent of terminal width.
"""

from __future__ import annotations

import argparse
import sys
import textwrap
from pathlib import Path

import pandas as pd

from . import __version__
from .design import Design
from .factors import AGE_BANDS, GLM_FACTORS, age_band
from .pipeline import fit_pricing_model
from .simulate import (
    HOLDOUT_YEAR,
    SPARSE_BREEDS,
    TRAIN_YEARS,
    current_tariff,
    simulate_policies,
)
from .tariff import Tariff
from .tweedie import decile_comparison, fit_tweedie, policy_rank_correlation, predict_rate
from .validate import compare_tariffs, one_way

DEFAULT_DIR = "work"


def _paths(directory: str) -> dict[str, Path]:
    root = Path(directory)
    return {
        "root": root,
        "policies": root / "policies.csv",
        "current": root / "current_tariff.json",
        "new": root / "new_tariff.json",
        "rates": root / "rate_table.csv",
    }


def _read_policies(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise SystemExit(f"error: {path} not found; run `pet-pricing-model simulate` first")
    return pd.read_csv(path, dtype={"excess": int})


def _load_tariff(path: Path, hint: str) -> Tariff:
    if not path.exists():
        raise SystemExit(f"error: {path} not found; run `pet-pricing-model {hint}` first")
    return Tariff.load(path)


# ---- commands --------------------------------------------------------------------------------


def cmd_simulate(args: argparse.Namespace) -> int:
    paths = _paths(args.dir)
    paths["root"].mkdir(parents=True, exist_ok=True)
    policies = simulate_policies(seed=args.seed, n_per_year=args.policies_per_year)
    policies.to_csv(paths["policies"], index=False, float_format="%.4f", lineterminator="\n")
    current_tariff().save(paths["current"])
    print(f"seed {args.seed}: {len(policies):,} policies written to {paths['policies']}")
    for year, g in policies.groupby("year"):
        print(
            f"  year {year}: {len(g):,} policies, {g['exposure'].sum():,.1f} policy-years, "
            f"{int(g['claim_count'].sum()):,} claims, incurred {g['incurred'].sum():,.0f}"
        )
    print(f"current tariff written to {paths['current']}")
    return 0


def cmd_fit(args: argparse.Namespace) -> int:
    paths = _paths(args.dir)
    policies = _read_policies(paths["policies"])
    train = policies[policies["year"].isin(TRAIN_YEARS)]
    model = fit_pricing_model(train, ridge=args.ridge)
    model.tariff.save(paths["new"])
    paths["rates"].write_text(model.tariff.to_rate_table_csv(), encoding="utf-8")
    print(
        f"trained on years {', '.join(map(str, TRAIN_YEARS))}: {len(train):,} policies, "
        f"{train['exposure'].sum():,.1f} policy-years"
    )
    for label, result in (("frequency", model.frequency), ("severity", model.severity)):
        print(textwrap.fill(f"{label}: {result.convergence_report()}", 80, subsequent_indent="  "))
    print(f"base rate (pure premium per policy-year): {model.tariff.base_rate:.2f}")
    print()
    print("Breed credibility (sparse breeds)")
    print(f"{'breed':<20}{'expected':>10}{'raw':>8}{'Z':>7}{'blended':>9}")
    for rec in model.credibility:
        if rec["breed"] in SPARSE_BREEDS:
            print(
                f"{rec['breed']:<20}{rec['expected_claims']:>10.1f}{rec['raw_ratio']:>8.3f}"
                f"{rec['z']:>7.3f}{rec['blended_ratio']:>9.3f}"
            )
    print()
    print(f"new tariff written to {paths['new']}")
    print(f"rate table written to {paths['rates']}")
    return 0


def _print_rate_table(tariff: Tariff) -> None:
    print(
        f"{tariff.name} tariff: base rate {tariff.base_rate:.2f} per policy-year, "
        f"loading {tariff.loading:.0%}"
    )
    print(f"{'factor':<14}{'level':<22}{'freq':>8}{'sev':>8}{'rel':>9}")
    for factor, levels in tariff.relativities.items():
        for level, rel in levels.items():
            freq = tariff.frequency.get(factor, {}).get(level)
            sev = tariff.severity.get(factor, {}).get(level)
            freq_txt = f"{freq:.3f}" if freq is not None else ""
            sev_txt = f"{sev:.3f}" if sev is not None else ""
            print(f"{factor:<14}{level:<22}{freq_txt:>8}{sev_txt:>8}{rel:>9.3f}")


def cmd_tariff(args: argparse.Namespace) -> int:
    paths = _paths(args.dir)
    tariff = _load_tariff(paths[args.which], "fit" if args.which == "new" else "simulate")
    if args.csv:
        sys.stdout.write(tariff.to_rate_table_csv())
    else:
        _print_rate_table(tariff)
    return 0


def _print_double_lift(table: pd.DataFrame) -> None:
    print(
        f"{'decile':>6}  {'new/current':>15}  {'exposure':>9}  {'claims':>6}  "
        f"{'LR current':>10}  {'LR new':>7}"
    )
    for row in table.itertuples():
        span = f"{row.ratio_min:.3f}-{row.ratio_max:.3f}"
        print(
            f"{row.decile:>6}  {span:>15}  {row.exposure:>9.1f}  {row.claims:>6}  "
            f"{row.lr_current:>10.3f}  {row.lr_new:>7.3f}"
        )


def cmd_validate(args: argparse.Namespace) -> int:
    paths = _paths(args.dir)
    policies = _read_policies(paths["policies"])
    current = _load_tariff(paths["current"], "simulate")
    new = _load_tariff(paths["new"], "fit")
    holdout = policies[policies["year"] == HOLDOUT_YEAR].reset_index(drop=True)
    result = compare_tariffs(holdout, current, new)

    print(
        f"Hold-out year {HOLDOUT_YEAR}: {len(holdout):,} policies, "
        f"{result.total_exposure:,.1f} policy-years"
    )
    print(f"  {result.total_claims:,} claims, incurred {result.total_incurred:,.0f}")
    print()
    print("Double-lift: deciles of new / current premium ratio (equal exposure)")
    print("LR = actual incurred / expected loss under that tariff (1.000 = priced right)")
    _print_double_lift(result.double_lift)
    print()
    print(f"Overall LR   current {result.overall_ae_current:.3f}   new {result.overall_ae_new:.3f}")
    print(f"Gini         current {result.gini_current:.4f}   new {result.gini_new:.4f}")

    if args.one_way:
        table = one_way(holdout, current, new)
        print()
        print("One-way actual vs expected on the hold-out year")
        print(f"{'factor':<14}{'level':<20}{'exposure':>10}{'AE current':>12}{'AE new':>9}")
        for row in table.itertuples():
            print(
                f"{row.factor:<14}{row.level:<20}{row.exposure:>10.1f}"
                f"{row.ae_current:>12.3f}{row.ae_new:>9.3f}"
            )

    if args.tweedie:
        train = policies[policies["year"].isin(TRAIN_YEARS)]
        design = Design.from_data(train, GLM_FACTORS)
        tweedie = fit_tweedie(design, train)
        fs_rate = new.pure_premium_rate(holdout)
        tw_rate = predict_rate(tweedie, design, holdout)
        table, rho = decile_comparison(holdout, fs_rate, tw_rate)
        print()
        print("Tweedie cross-check (power 1.5) on pure premium per policy-year")
        print(f"{'decile':>6}{'freq x sev':>12}{'tweedie':>10}{'actual':>10}")
        for row in table.itertuples():
            print(f"{row.decile:>6}{row.freq_sev:>12.2f}{row.tweedie:>10.2f}{row.actual:>10.2f}")
        print(f"Spearman over decile means: {rho:.3f}")
        print(f"Spearman per policy: {policy_rank_correlation(fs_rate, tw_rate):.3f}")
    return 0


def cmd_quote(args: argparse.Namespace) -> int:
    paths = _paths(args.dir)
    tariff = _load_tariff(paths[args.tariff], "fit" if args.tariff == "new" else "simulate")
    if (args.age is None) == (args.age_band is None):
        raise SystemExit("error: give exactly one of --age and --age-band")
    band = args.age_band if args.age_band is not None else age_band(args.age)
    policy = {
        "breed": args.breed,
        "age_band": band,
        "region": args.region,
        "excess": args.excess,
    }
    if args.species:
        policy["species"] = args.species
    try:
        quote = tariff.price(policy)
    except ValueError as exc:
        raise SystemExit(f"error: {exc}") from exc
    species = tariff.breeds[args.breed]["species"]
    age_txt = f"age {args.age}" if args.age is not None else f"age band {band}"
    print(
        f"quote ({tariff.name} tariff): {species} {args.breed}, {age_txt}, {args.region}, "
        f"excess {args.excess}"
    )
    print(f"  {'base rate (pure premium per policy-year)':<44}{quote.base_rate:>10.2f}")
    for factor, level, rel in quote.factors:
        print(f"  x {factor:<14}{level:<28}{rel:>10.3f}")
    print(f"  {'= pure premium':<44}{quote.pure_premium:>10.2f}")
    print(f"  {f'x loading {1 + quote.loading:.2f}':<44}{quote.premium:>10.2f}  premium per year")
    return 0


# ---- parser ----------------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pet-pricing-model",
        description="Pet insurance pricing: frequency-severity GLM, credibility, double-lift.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    def add_dir(p: argparse.ArgumentParser) -> None:
        p.add_argument("--dir", default=DEFAULT_DIR, help="work directory (default: %(default)s)")

    p = sub.add_parser("simulate", help="generate three policy years and the current tariff")
    add_dir(p)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--policies-per-year", type=int, default=15_000)
    p.set_defaults(func=cmd_simulate)

    p = sub.add_parser("fit", help="fit the new tariff on years 1 and 2")
    add_dir(p)
    p.add_argument("--ridge", type=float, default=0.0, help="ridge penalty on non-intercept terms")
    p.set_defaults(func=cmd_fit)

    p = sub.add_parser("tariff", help="print a rate table")
    add_dir(p)
    p.add_argument("--which", choices=("new", "current"), default="new")
    p.add_argument("--csv", action="store_true", help="print the CSV rate table")
    p.set_defaults(func=cmd_tariff)

    p = sub.add_parser("validate", help="compare new and current tariffs on the hold-out year")
    add_dir(p)
    p.add_argument("--one-way", action="store_true", help="add one-way actual vs expected")
    p.add_argument("--tweedie", action="store_true", help="add the Tweedie cross-check")
    p.set_defaults(func=cmd_validate)

    p = sub.add_parser("quote", help="price one policy")
    add_dir(p)
    p.add_argument("--breed", required=True)
    p.add_argument("--species", choices=("dog", "cat"))
    p.add_argument("--age", type=int, help="age in whole years")
    p.add_argument("--age-band", choices=AGE_BANDS)
    p.add_argument("--region", required=True)
    p.add_argument("--excess", type=int, choices=(0, 100, 250), required=True)
    p.add_argument("--tariff", choices=("new", "current"), default="new")
    p.set_defaults(func=cmd_quote)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
