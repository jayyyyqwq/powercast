import numpy as np
import pytest

from powercast.ablation import ablate
from powercast.cli import main
from powercast.data import HOURS, Market, read_csv, synthetic_market
from powercast.features import GROUPS, WARMUP, build_features
from powercast.models import CopyColumn
from powercast.stats import diebold_mariano
from powercast.walkforward import walk_forward

SMALL = synthetic_market(days=70, seed=1)


def test_diebold_mariano_preserves_small_tail_probability() -> None:
    loss_a = np.tile([1.0, 3.0], 20)
    result = diebold_mariano(loss_a, np.zeros_like(loss_a), lags=0)
    assert 0 < result.p_value < 1e-25


def test_market_validation() -> None:
    ok = np.ones(48)
    Market(ok, ok, ok)
    with pytest.raises(ValueError):
        Market(np.ones(30), np.ones(30), np.ones(30))  # not whole days
    with pytest.raises(ValueError):
        Market(ok, np.ones(24), ok)
    with pytest.raises(ValueError):
        Market(np.full(24, np.nan), np.ones(24), np.ones(24))


def test_synthetic_market_is_deterministic_and_positive() -> None:
    a, b = synthetic_market(40, seed=3), synthetic_market(40, seed=3)
    assert np.array_equal(a.price, b.price) and a.days == 40
    assert (a.price >= 1.0).all()
    assert not np.array_equal(a.price, synthetic_market(40, seed=4).price)


def test_csv_round_trip_and_errors(tmp_path) -> None:
    m = synthetic_market(3, seed=0)
    path = tmp_path / "m.csv"
    rows = ["price,load_forecast,wind_forecast"] + [
        f"{p},{lf},{wf}" for p, lf, wf in zip(m.price, m.load_fc, m.wind_fc, strict=True)
    ]
    path.write_text("\n".join(rows), encoding="utf-8")
    back = read_csv(path)
    assert back.days == 3 and np.allclose(back.price, m.price)
    bad = tmp_path / "bad.csv"
    bad.write_text("a,b\n1,2\n", encoding="utf-8")
    with pytest.raises(ValueError):
        read_csv(bad)


def test_features_shape_names_and_groups() -> None:
    x, names = build_features(SMALL)
    assert x.shape == (len(SMALL.price) - WARMUP, len(names))
    assert set(names) == {c for g in GROUPS.values() for c in g}
    x2, names2 = build_features(SMALL, ("calendar",))
    assert names2 == list(GROUPS["calendar"]) and x2.shape[1] == 4
    with pytest.raises(ValueError):
        build_features(SMALL, ("nonsense",))


def test_price_features_never_use_a_price_less_than_24_hours_old() -> None:
    base, _ = build_features(SMALL)
    j = 400  # tamper with the price at hour j
    price = SMALL.price.copy()
    price[j] += 999.0
    tampered, names = build_features(Market(price, SMALL.load_fc, SMALL.wind_fc))
    changed_rows = np.flatnonzero((base != tampered).any(axis=1)) + WARMUP
    assert changed_rows.min() >= j + 24, "a feature used a price from the last 24 hours"
    assert [n for n in names if n.startswith("load")] == ["load_fc"]


def test_walk_forward_shapes_and_persistence_content() -> None:
    fc = walk_forward(SMALL, ("persistence-24", "ridge"), test_start_day=40, refit_every=7)
    assert len(fc.y_true) == (SMALL.days - 40) * HOURS
    first_hour = 40 * HOURS
    assert np.allclose(
        fc.predictions["persistence-24"][:HOURS], SMALL.price[first_hour - 24 : first_hour]
    )
    assert fc.mae("ridge") > 0 and fc.rmse("ridge") >= fc.mae("ridge")
    assert fc.daily_loss("ridge").shape == (SMALL.days - 40,)


def test_walk_forward_never_peeks_at_the_future() -> None:
    """Rewrite everything after day 55: forecasts for days before 55 must not move."""
    model = ("ridge", "gradient-boosting")
    base = walk_forward(SMALL, model, test_start_day=40, refit_every=7)

    price, load, wind = SMALL.price.copy(), SMALL.load_fc.copy(), SMALL.wind_fc.copy()
    cut = 55 * HOURS
    price[cut:] += 500.0
    load[cut:] *= 3.0
    wind[cut:] = 0.0
    other = walk_forward(Market(price, load, wind), model, test_start_day=40, refit_every=7)

    safe = (55 - 40) * HOURS
    for name in model:
        assert np.array_equal(base.predictions[name][:safe], other.predictions[name][:safe]), name


def test_walk_forward_validates_arguments() -> None:
    with pytest.raises(ValueError):
        walk_forward(SMALL, ("nope",))
    with pytest.raises(ValueError):
        walk_forward(SMALL, ("persistence-24",), groups=("calendar",))
    with pytest.raises(ValueError):
        walk_forward(SMALL, ("ridge",), test_start_day=5)
    with pytest.raises(ValueError):
        walk_forward(SMALL, ("ridge",), test_start_day=SMALL.days)


def test_copy_column_model() -> None:
    x = np.array([[1.0, 5.0], [2.0, 6.0]])
    assert CopyColumn(1).fit(x, x[:, 0]).predict(x).tolist() == [5.0, 6.0]


def test_diebold_mariano_identical_and_clearly_different() -> None:
    rng = np.random.default_rng(0)
    a = np.abs(rng.normal(3, 1, 200))
    same = diebold_mariano(a, a.copy())
    assert same.statistic == 0.0 and same.p_value == pytest.approx(1.0)

    better = diebold_mariano(a, a + 1.0 + rng.normal(0, 0.2, 200))
    assert better.statistic < 0 and better.p_value < 0.001 and better.mean_diff < 0

    noise = diebold_mariano(a, a + rng.normal(0, 1.0, 200))
    assert noise.p_value > 0.01


def test_diebold_mariano_widens_with_autocorrelated_differences() -> None:
    rng = np.random.default_rng(1)
    d = np.zeros(300)
    for i in range(1, 300):
        d[i] = 0.9 * d[i - 1] + rng.normal()
    d += 0.3
    naive = diebold_mariano(d, np.zeros(300), lags=0)
    robust = diebold_mariano(d, np.zeros(300), lags=10)
    assert abs(robust.statistic) < abs(naive.statistic)


def test_diebold_mariano_validation() -> None:
    with pytest.raises(ValueError):
        diebold_mariano(np.ones(5), np.ones(5))
    with pytest.raises(ValueError):
        diebold_mariano(np.ones(20), np.ones(19))


def test_ablation_finds_that_exogenous_inputs_matter_on_this_market() -> None:
    full, rows = ablate(SMALL, "ridge", test_start_day=40, refit_every=7)
    assert {r.removed for r in rows} == set(GROUPS)
    assert rows[0].removed == "exogenous" and rows[0].change > 1.0
    assert full > 0


def test_cli_demo_and_run(tmp_path, capsys) -> None:
    assert main(["demo", "--days", "100"]) == 0
    out = capsys.readouterr().out
    assert "Diebold-Mariano" in out and "ablation for" in out

    path = tmp_path / "m.csv"
    m = synthetic_market(100, seed=2)
    rows = ["price,load_forecast,wind_forecast"] + [
        f"{p},{lf},{wf}" for p, lf, wf in zip(m.price, m.load_fc, m.wind_fc, strict=True)
    ]
    path.write_text("\n".join(rows), encoding="utf-8")
    assert main(["run", str(path), "--refit-every", "7"]) == 0


def test_csv_with_bom_blank_and_bad_cells(tmp_path) -> None:
    ok = tmp_path / "ok.csv"
    rows = ["price,load_forecast,wind_forecast"] + ["1,2,3"] * 24
    ok.write_bytes(("﻿" + "\n".join(rows) + "\n").encode("utf-8"))
    assert read_csv(ok).days == 1

    blank = tmp_path / "blank.csv"
    blank.write_text("price,load_forecast,wind_forecast\n1,,3\n", encoding="utf-8")
    with pytest.raises(ValueError, match="line 2, column 'load_forecast'"):
        read_csv(blank)

    short = tmp_path / "short.csv"
    short.write_text("price,load_forecast,wind_forecast\n1,2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="line 2"):
        read_csv(short)

    nan = tmp_path / "nan.csv"
    nan.write_text("price,load_forecast,wind_forecast\n" + "nan,2,3\n" * 24, encoding="utf-8")
    with pytest.raises(ValueError):
        read_csv(nan)


def test_diebold_mariano_needs_enough_origins_and_finite_losses() -> None:
    with pytest.raises(ValueError, match="at least 30"):
        diebold_mariano(np.ones(29), np.ones(29))
    bad = np.ones(40)
    bad[3] = np.nan
    with pytest.raises(ValueError, match="finite"):
        diebold_mariano(bad, np.ones(40))


def test_refit_every_must_be_positive() -> None:
    for n in (0, -3):
        with pytest.raises(ValueError, match="refit_every"):
            walk_forward(SMALL, ("ridge",), test_start_day=40, refit_every=n)


def test_cli_reports_bad_input_without_a_traceback(tmp_path, capsys) -> None:
    assert main(["run", str(tmp_path / "missing.csv")]) == 1
    assert "powercast:" in capsys.readouterr().err


def test_short_constant_market_reports_persistence_winner(tmp_path, capsys) -> None:
    path = tmp_path / "constant.csv"
    path.write_text("price,load_forecast,wind_forecast\n" + "42,5,2\n" * (42 * 24))
    assert main(["run", str(path)]) == 0
    report = capsys.readouterr().out
    assert "fewer than 30 forecast days" in report
    assert "ablation for ridge" in report
