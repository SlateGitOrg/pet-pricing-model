from __future__ import annotations

import pytest
from helpers import clean

from pet_pricing_model.cli import main


def _run(capsys, *argv):
    code = main(list(argv))
    assert code == 0
    return capsys.readouterr().out


@pytest.fixture(scope="module")
def workdir(tmp_path_factory):
    return tmp_path_factory.mktemp("work")


@pytest.fixture(scope="module")
def pipeline(workdir):
    d = str(workdir)
    main(["simulate", "--dir", d, "--seed", "5", "--policies-per-year", "3000"])
    main(["fit", "--dir", d])
    return d


def test_simulate_output_and_files(capsys, tmp_path):
    out = _run(
        capsys, "simulate", "--dir", str(tmp_path), "--seed", "1", "--policies-per-year", "400"
    )
    text = clean(out)
    assert "1,200 policies" in text and "year 3: 400 policies" in text
    assert (tmp_path / "policies.csv").exists() and (tmp_path / "current_tariff.json").exists()


def test_same_seed_gives_identical_rate_table(tmp_path):
    for name in ("a", "b"):
        d = str(tmp_path / name)
        main(["simulate", "--dir", d, "--seed", "11", "--policies-per-year", "2000"])
        main(["fit", "--dir", d])
    a = (tmp_path / "a" / "rate_table.csv").read_bytes()
    b = (tmp_path / "b" / "rate_table.csv").read_bytes()
    assert a == b and len(a) > 500
    assert (tmp_path / "a" / "policies.csv").read_bytes() == (
        tmp_path / "b" / "policies.csv"
    ).read_bytes()


def test_fit_reports_convergence_and_sparse_breeds(pipeline, capsys):
    out = clean(_run(capsys, "fit", "--dir", pipeline))
    assert "poisson IRLS converged" in out and "gamma IRLS converged" in out
    assert "Breed credibility" in out and "Exotic Shorthair" in out


def test_fit_output_lines_stay_under_80_columns_without_collapsing(pipeline, capsys):
    raw = _run(capsys, "fit", "--dir", pipeline)
    # the two "written to <dir>" lines carry the caller's directory, so leave them out
    lines = [ln for ln in raw.splitlines() if "written to" not in ln]
    assert len(lines) > 10 and max(len(ln) for ln in lines) <= 80


def test_validate_prints_double_lift_and_gini(pipeline, capsys):
    out = clean(_run(capsys, "validate", "--dir", pipeline))
    assert "Double-lift" in out and "Gini current" in out
    assert "claims LR current LR new" in out and "Overall LR current" in out


def test_validate_tables_are_stable_under_terminal_width(pipeline, capsys, monkeypatch):
    outputs = []
    for columns in ("80", "200"):
        monkeypatch.setenv("COLUMNS", columns)
        outputs.append(_run(capsys, "validate", "--dir", pipeline, "--one-way", "--tweedie"))
    assert outputs[0] == outputs[1]
    assert "Spearman over decile means" in outputs[0]
    assert "Spearman per policy" in outputs[0]
    assert all(len(line) <= 80 for line in outputs[0].splitlines())


def test_quote_prints_breakdown(pipeline, capsys):
    out = clean(
        _run(
            capsys,
            "quote",
            "--dir",
            pipeline,
            "--breed",
            "Labrador",
            "--age",
            "10",
            "--region",
            "London",
            "--excess",
            "100",
        )  # fmt: skip
    )
    assert "dog Labrador, age 10, London, excess 100" in out
    assert "x age_band 10-11" in out and "x loading 1.30" in out
    assert "= pure premium" in out and "premium per year" in out


def test_quote_amounts_share_one_right_edge(pipeline, capsys):
    out = _run(
        capsys, "quote", "--dir", pipeline, "--breed", "Labrador", "--age", "10",
        "--region", "London", "--excess", "100",
    )  # fmt: skip
    edges = {
        len(line.split("  premium per year")[0])
        for line in out.splitlines()
        if line.startswith("  ")
        and ("base rate" in line or "pure premium" in line or "loading" in line)
    }
    assert len(edges) == 1


def test_quote_errors_exit_cleanly(pipeline):
    with pytest.raises(SystemExit, match="exactly one"):
        main(["quote", "--dir", pipeline, "--breed", "Labrador", "--region", "London",
              "--excess", "0"])  # fmt: skip
    with pytest.raises(SystemExit, match="breed"):
        main(["quote", "--dir", pipeline, "--breed", "Unicorn", "--age", "3",
              "--region", "London", "--excess", "0"])  # fmt: skip


def test_tariff_command_prints_table_and_csv(pipeline, capsys):
    table = clean(_run(capsys, "tariff", "--dir", pipeline))
    assert table.startswith("new tariff: base rate")
    csv = _run(capsys, "tariff", "--dir", pipeline, "--csv")
    assert csv.startswith("factor,level,frequency_relativity")
    current = clean(_run(capsys, "tariff", "--dir", pipeline, "--which", "current"))
    assert current.startswith("current tariff")


def test_missing_files_give_a_hint(tmp_path):
    with pytest.raises(SystemExit, match="simulate"):
        main(["fit", "--dir", str(tmp_path)])
