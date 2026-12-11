"""The maps and controls (M4): rotation, ridge, the token table and ``lir fit``.

The first tests use synthetic states. Then the stage runs end to end on a tiny
random model. The last tests check the maps ``lir fit`` wrote for the real
models; they skip until it has run.
"""

import json

import numpy as np
import pandas as pd
import pytest

from conftest import REPO_CONFIG, _toy_run
from lir import extract, maps, sweep
from lir.config import load_config
from lir.manifest import frozen_settings, read_manifest
from lir.maps import (
    Moments,
    RidgeMap,
    RotationMap,
    TokenTableBuilder,
    fit_ridge,
    fit_rotation,
    fit_token_table,
    held_out_error,
    ridge_weights,
    rotation_from_moments,
    select_positions,
)

QUIET = lambda line: None  # noqa: E731


def random_rotation(rng, d):
    q, _ = np.linalg.qr(rng.standard_normal((d, d)))
    return q


def direct_rotation(src, rcv):
    """The spec's recipe written out on centered arrays, to check the fit from sums against."""
    z_src, z_rcv = src - src.mean(axis=0), rcv - rcv.mean(axis=0)
    u, _, vt = np.linalg.svd(z_src.T @ z_rcv, full_matrices=False)
    return u @ vt, np.linalg.norm(z_rcv) / np.linalg.norm(z_src)


def white(rng, n, d):
    """Rows with a mean of exactly zero and a sample covariance of exactly the identity."""
    x = rng.standard_normal((n, d))
    q, _ = np.linalg.qr(x - x.mean(axis=0))
    return q * np.sqrt(n)


@pytest.mark.parametrize("d_src, d_rcv", [(12, 20), (20, 12), (16, 16)])
def test_rotation_is_orthonormal(d_src, d_rcv):
    rng = np.random.default_rng(0)
    mapping = fit_rotation(rng.standard_normal((300, d_src)), rng.standard_normal((300, d_rcv)))
    r = mapping.rotation
    assert r.shape == (d_src, d_rcv)
    square = r @ r.T if d_src <= d_rcv else r.T @ r
    assert np.abs(square - np.eye(min(d_src, d_rcv))).max() < 1e-5   # the M4 acceptance tolerance


def test_recovers_a_planted_rotation_scale_and_offset():
    rng = np.random.default_rng(1)
    src = rng.standard_normal((400, 16)) * rng.uniform(0.5, 3.0, 16) + rng.standard_normal(16)
    rotation = random_rotation(rng, 16)
    rcv = 2.5 * (src - src.mean(axis=0)) @ rotation + rng.standard_normal(16)
    mapping = fit_rotation(src, rcv)
    assert np.allclose(mapping.rotation, rotation, atol=1e-8)
    assert abs(mapping.scale - 2.5) < 1e-9
    out = mapping.apply(src)
    assert out.dtype == np.float32 and np.allclose(out, rcv, atol=1e-4)


def test_recovers_a_planted_rotation_into_a_wider_receiver():
    """The case of Qwen into Granite: 1,536 dimensions into 2,048."""
    rng = np.random.default_rng(7)
    src = rng.standard_normal((400, 12)) * rng.uniform(0.5, 3.0, 12)
    rotation = random_rotation(rng, 20)[:12]            # 12 x 20 with orthonormal rows
    rcv = 0.4 * (src - src.mean(axis=0)) @ rotation + rng.standard_normal(20)
    mapping = fit_rotation(src, rcv)
    assert np.allclose(mapping.rotation, rotation, atol=1e-8) and abs(mapping.scale - 0.4) < 1e-9
    assert np.allclose(mapping.apply(src), rcv, atol=1e-4)


def test_scale_is_the_ratio_of_frobenius_norms():
    rng = np.random.default_rng(2)
    src, rcv = rng.standard_normal((200, 8)), 7.0 * rng.standard_normal((200, 12))
    mapping = fit_rotation(src, rcv)
    expected = np.linalg.norm(rcv - rcv.mean(axis=0)) / np.linalg.norm(src - src.mean(axis=0))
    assert abs(mapping.scale - expected) < 1e-12
    assert np.allclose(mapping.mu_src, src.mean(axis=0)) and np.allclose(mapping.mu_rcv, rcv.mean(axis=0))
    # One scale for all: translated states keep the receiver's overall centered norm.
    moved = mapping.apply(src) - mapping.mu_rcv
    assert abs(np.linalg.norm(moved) / np.linalg.norm(rcv - rcv.mean(axis=0)) - 1) < 1e-5


def test_a_narrow_source_writes_only_part_of_a_wide_receiver():
    rng = np.random.default_rng(3)
    mapping = fit_rotation(rng.standard_normal((300, 6)), rng.standard_normal((300, 10)))
    moved = mapping.apply(rng.standard_normal((50, 6))) - mapping.mu_rcv
    assert np.linalg.matrix_rank(moved.astype(np.float64), tol=1e-4) == 6


def test_diag_divides_by_the_spread_and_restores_it():
    """Source and receiver agree up to a rotation only after each coordinate is divided by its spread."""
    rng = np.random.default_rng(4)
    z = white(rng, 500, 10)
    rotation = random_rotation(rng, 10)
    spread_src, spread_rcv = rng.uniform(0.1, 20.0, 10), rng.uniform(0.1, 20.0, 10)
    src = z * spread_src + rng.standard_normal(10)
    rcv = (z @ rotation) * spread_rcv + rng.standard_normal(10)
    with_diag = fit_rotation(src, rcv, "diag")
    assert np.allclose(with_diag.apply(src), rcv, atol=1e-3)
    assert np.allclose(with_diag.sd_src, spread_src) and np.allclose(with_diag.sd_rcv, spread_rcv)
    without = fit_rotation(src, rcv, "none")
    assert without.sd_src is None and np.abs(without.apply(src) - rcv).max() > 1.0


def test_diag_survives_a_coordinate_that_never_varies():
    rng = np.random.default_rng(5)
    src, rcv = rng.standard_normal((100, 6)), rng.standard_normal((100, 6))
    src[:, 2], rcv[:, 4] = 3.0, -1.0
    out = fit_rotation(src, rcv, "diag").apply(src)
    assert np.isfinite(out).all()


def test_fit_rejects_bad_input():
    rng = np.random.default_rng(6)
    with pytest.raises(ValueError):
        fit_rotation(rng.standard_normal((10, 4)), rng.standard_normal((11, 4)))
    with pytest.raises(ValueError):
        fit_rotation(rng.standard_normal((10, 4)), rng.standard_normal((10, 4)), "sweep")


def test_select_positions():
    assert select_positions(100, 100, 0).tolist() == list(range(100))
    assert select_positions(40, 100, 0).tolist() == list(range(40))
    drawn = select_positions(1000, 100, 0, key=(0, 0))
    assert len(drawn) == 100 and len(set(drawn.tolist())) == 100 and np.all(np.diff(drawn) > 0)
    assert np.array_equal(drawn, select_positions(1000, 100, 0, key=(0, 0)))       # the same draw every time
    assert not np.array_equal(drawn, select_positions(1000, 100, 0, key=(1, 0)))   # each map has its own
    assert not np.array_equal(drawn, select_positions(1000, 100, 1, key=(0, 0)))   # and the seed matters


def test_token_table_shrinks_toward_the_overall_mean():
    states = np.array([[1.0, 0.0], [3.0, 0.0], [0.0, 8.0]])
    table = fit_token_table([5, 5, 9], states)
    overall = states.mean(axis=0)
    assert np.allclose(table.overall, overall)
    got = table.lookup([9, 5, 7, 5])
    assert np.allclose(got[0], (states[2] + overall) / 2)                # seen once: halfway to the overall mean
    assert np.allclose(got[1], (states[0] + states[1] + overall) / 3)    # seen twice
    assert np.allclose(got[2], overall)                                  # never seen
    assert np.allclose(got[3], got[1])
    assert got.dtype == np.float32
    with pytest.raises(ValueError):
        fit_token_table([1, 2], states)


def test_token_table_handles_ids_outside_the_seen_range():
    table = fit_token_table([10, 20], np.array([[1.0], [3.0]]))
    assert np.allclose(table.lookup([0, 15, 99])[:, 0], [2.0, 2.0, 2.0])


# --------------------------------------------------------------------------- fitting from sums


def test_moments_add_up_across_chunks_and_parts():
    rng = np.random.default_rng(10)
    x, y = rng.standard_normal((500, 7)), rng.standard_normal((500, 9))
    whole = Moments.of(x, y, with_xtx=True)
    parts = Moments.of(x[:123], y[:123], with_xtx=True) + Moments.of(x[123:], y[123:], with_xtx=True)
    assert whole.n == parts.n == 500
    for name in ("sx", "sy", "sxx", "syy", "xty", "xtx"):
        assert np.allclose(getattr(whole, name), getattr(parts, name), rtol=1e-12, atol=1e-12)
    assert np.allclose(whole.xty, x.T @ y) and np.allclose(whole.xtx, x.T @ x)
    assert (Moments.of(x, y) + whole).xtx is None                       # x^T x is kept only if every part has it
    with pytest.raises(ValueError):
        Moments.of(x, y[:10])


@pytest.mark.parametrize("d_src, d_rcv", [(12, 20), (20, 12)])
def test_the_fit_from_sums_matches_the_recipe_on_centered_arrays(d_src, d_rcv):
    rng = np.random.default_rng(11)
    src = rng.standard_normal((600, d_src)) * rng.uniform(0.2, 4.0, d_src) + 5.0 * rng.standard_normal(d_src)
    rcv = rng.standard_normal((600, d_rcv)) + src @ rng.standard_normal((d_src, d_rcv)) - 3.0
    rotation, scale = direct_rotation(src, rcv)
    from_sums = rotation_from_moments(Moments.of(src[:250], rcv[:250]) + Moments.of(src[250:], rcv[250:]))
    assert np.abs(from_sums.rotation - rotation).max() < 1e-9
    assert abs(from_sums.scale - scale) < 1e-12
    # With diag, the recipe runs on coordinates divided by their spread.
    sd_src, sd_rcv = src.std(axis=0), rcv.std(axis=0)
    rotation, scale = direct_rotation(src / sd_src, rcv / sd_rcv)
    with_diag = fit_rotation(src, rcv, "diag")
    assert np.abs(with_diag.rotation - rotation).max() < 1e-9 and abs(with_diag.scale - scale) < 1e-12
    assert np.allclose(with_diag.sd_src, sd_src) and np.allclose(with_diag.sd_rcv, sd_rcv)


def test_random_rotation():
    for d_src, d_rcv in ((6, 10), (10, 6), (8, 8)):
        r = maps.random_rotation(d_src, d_rcv, seed=0, key=(0,))
        assert r.shape == (d_src, d_rcv)
        assert RotationMap(np.zeros(d_src), np.zeros(d_rcv), r, 1.0).orthonormality_error() < 1e-12
    first = maps.random_rotation(6, 10, 0, key=(0,))
    assert np.array_equal(first, maps.random_rotation(6, 10, 0, key=(0,)))
    assert not np.allclose(first, maps.random_rotation(6, 10, 0, key=(1,)))
    assert not np.allclose(first, maps.random_rotation(6, 10, 1, key=(0,)))


# --------------------------------------------------------------------------- ridge


def planted(rng, n, d_src=10, d_rcv=14, noise=0.0):
    x = rng.standard_normal((n, d_src)) * rng.uniform(0.5, 2.0, d_src) + rng.standard_normal(d_src)
    w = rng.standard_normal((d_src, d_rcv))
    y = (x - x.mean(axis=0)) @ w + rng.standard_normal(d_rcv) + noise * rng.standard_normal((n, d_rcv))
    return x, y, w


def test_ridge_recovers_a_planted_linear_map_when_the_penalty_is_small():
    rng = np.random.default_rng(12)
    x, y, w = planted(rng, 400)
    mu_x, mu_y, fitted = ridge_weights(Moments.of(x, y, with_xtx=True), 1e-10)
    assert np.allclose(fitted, w, atol=1e-6)
    assert np.allclose(mu_x, x.mean(axis=0)) and np.allclose(mu_y, y.mean(axis=0))
    _, _, shrunk = ridge_weights(Moments.of(x, y, with_xtx=True), 100.0)
    assert np.linalg.norm(shrunk) < 0.1 * np.linalg.norm(w)             # a large penalty shrinks the map
    with pytest.raises(ValueError):
        ridge_weights(Moments.of(x, y), 1.0)


def test_ridge_penalty_is_a_multiple_of_the_mean_diagonal():
    rng = np.random.default_rng(13)
    x, y, _ = planted(rng, 300, noise=1.0)
    z = x - x.mean(axis=0)
    penalty = 0.5 * np.trace(z.T @ z) / z.shape[1]
    expected = np.linalg.solve(z.T @ z + penalty * np.eye(z.shape[1]), z.T @ (y - y.mean(axis=0)))
    assert np.allclose(ridge_weights(Moments.of(x, y, with_xtx=True), 0.5)[2], expected, atol=1e-9)


def test_ridge_with_diag_runs_on_standardized_coordinates():
    rng = np.random.default_rng(14)
    x, y, _ = planted(rng, 300, noise=1.0)
    sd_x, sd_y = x.std(axis=0), y.std(axis=0)
    _, _, standardized = ridge_weights(Moments.of(x / sd_x, y / sd_y, with_xtx=True), 0.5)
    _, _, raw = ridge_weights(Moments.of(x, y, with_xtx=True), 0.5, "diag")
    assert np.allclose(raw, standardized / sd_x[:, None] * sd_y[None, :], atol=1e-9)


def test_held_out_error_from_sums_matches_the_arrays():
    rng = np.random.default_rng(15)
    x, y, _ = planted(rng, 300, noise=2.0)
    train, held = slice(0, 240), slice(240, 300)
    mu_x, mu_y, w = ridge_weights(Moments.of(x[train], y[train], with_xtx=True), 0.1)
    mse, r2 = held_out_error(mu_x, mu_y, w, Moments.of(x[held], y[held], with_xtx=True))
    residual = y[held] - (mu_y + (x[held] - mu_x) @ w)
    assert abs(mse - (residual**2).sum() / 60) < 1e-9
    assert abs(r2 - (1 - (residual**2).sum() / ((y[held] - y[held].mean(axis=0)) ** 2).sum())) < 1e-9


def test_the_penalty_with_the_lowest_held_out_error_is_kept():
    rng = np.random.default_rng(16)
    grid = [0.01, 0.1, 1.0, 10.0, 100.0]
    x, y, _ = planted(rng, 60, d_src=30, d_rcv=8, noise=6.0)             # few noisy pairs: a small penalty overfits
    train, held = Moments.of(x[:45], y[:45], with_xtx=True), Moments.of(x[45:], y[45:], with_xtx=True)
    flex, search = fit_ridge(train, held, grid, norm=3.0)
    direct = {}
    for multiplier in grid:
        mu_x, mu_y, w = ridge_weights(train, multiplier)
        direct[multiplier] = ((y[45:] - (mu_y + (x[45:] - mu_x) @ w)) ** 2).sum() / 15
    assert search["penalty"] == min(direct, key=direct.get) and search["penalty"] > 0.01
    assert all(abs(search["held_out_mse"][str(k)] - v) < 1e-8 for k, v in direct.items())
    assert search["train_positions"] == 45 and search["held_out_positions"] == 15
    # The kept map is refit on every pair with that penalty.
    _, _, refit = ridge_weights(train + held, search["penalty"])
    assert np.allclose(flex.weights, refit) and flex.penalty == search["penalty"]
    # A clean linear relation wants the smallest penalty, and the record says the grid's edge was hit.
    x, y, _ = planted(rng, 300)
    _, search = fit_ridge(Moments.of(x[:240], y[:240], with_xtx=True), Moments.of(x[240:], y[240:], with_xtx=True), grid, 1.0)
    assert search["penalty"] == 0.01 and search["at_edge_of_grid"]
    with pytest.raises(ValueError):
        fit_ridge(train, Moments.of(x[:0], y[:0], with_xtx=True), grid, 1.0)


def test_a_ridge_map_writes_every_state_at_the_same_centered_norm():
    rng = np.random.default_rng(17)
    x, y, _ = planted(rng, 300, noise=1.0)
    half = Moments.of(x[:240], y[:240], with_xtx=True), Moments.of(x[240:], y[240:], with_xtx=True)
    norm = float(np.linalg.norm(y - y.mean(axis=0), axis=1).mean())
    flex, _ = fit_ridge(*half, [0.01, 1.0], norm)
    out = flex.apply(x)
    assert out.dtype == np.float32
    assert np.allclose(np.linalg.norm(out - flex.mu_rcv, axis=1), norm, rtol=1e-5)
    # The rescaling changes lengths only: each output points the way the ridge prediction does.
    raw = flex.predict(x) - flex.mu_rcv
    moved = out - flex.mu_rcv
    cosine = (raw * moved).sum(axis=1) / (np.linalg.norm(raw, axis=1) * np.linalg.norm(moved, axis=1))
    assert np.allclose(cosine, 1.0, atol=1e-6)


# --------------------------------------------------------------------------- the token table in chunks, and files


def test_a_token_table_built_in_parts_matches_one_built_at_once():
    rng = np.random.default_rng(18)
    ids, states = rng.integers(0, 40, 600), rng.standard_normal((600, 5))
    whole = fit_token_table(ids, states)
    builder = TokenTableBuilder(np.unique(ids), 5)
    for start in range(0, 600, 170):
        builder.add(ids[start:start + 170], states[start:start + 170])
    parts = builder.finish()
    assert np.array_equal(whole.token_ids, parts.token_ids)
    assert np.allclose(whole.means, parts.means, atol=1e-6) and np.allclose(whole.overall, parts.overall, atol=1e-6)
    assert np.allclose(whole.overall, states.mean(axis=0), atol=1e-6)
    with pytest.raises(ValueError):
        TokenTableBuilder(np.array([1, 2]), 5).add([3], states[:1])


def test_maps_survive_a_round_trip_to_disk(tmp_path):
    rng = np.random.default_rng(19)
    src, rcv = rng.standard_normal((200, 12)), rng.standard_normal((200, 20))
    for setting in ("none", "diag"):
        fitted = fit_rotation(src, rcv, setting)
        fitted.save(tmp_path / "rotation.npz")
        loaded = RotationMap.load(tmp_path / "rotation.npz")
        assert loaded.rotation.dtype == np.float32 and (loaded.sd_src is None) == (setting == "none")
        assert np.allclose(loaded.apply(src), fitted.apply(src), atol=1e-4)
        assert loaded.orthonormality_error() < 1e-5
    x, y, _ = planted(rng, 300, noise=1.0)
    flex, _ = fit_ridge(Moments.of(x[:240], y[:240], with_xtx=True), Moments.of(x[240:], y[240:], with_xtx=True), [0.1], 2.0)
    flex.save(tmp_path / "ridge.npz")
    loaded = RidgeMap.load(tmp_path / "ridge.npz")
    assert loaded.penalty == 0.1 and loaded.norm == 2.0
    assert np.allclose(loaded.apply(x), flex.apply(x), atol=1e-4)


def test_pairs_carry_the_rows_of_both_states():
    # The upstream case: A splits "hello world" as "hel|lo| world" and B as "hello| wor|ld". Each index
    # starts with another document, so the rows do not start at 0.
    def index(doc_spans):
        rows = []
        for doc_id, spans in doc_spans.items():
            for pos, (a, b) in enumerate(spans, start=1):
                rows.append({"class": "web", "split": "fit", "row": len(rows), "doc_id": doc_id, "pos": pos,
                             "token_id": 7, "char_start": a, "char_end": b})
        return pd.DataFrame(rows)

    docs_a = maps._documents(index({"first": [(0, 4), (4, 9)], "hello": [(0, 3), (3, 5), (5, 11)]}))
    docs_b = maps._documents(index({"first": [(0, 9)], "hello": [(0, 5), (5, 9), (9, 11)]}))
    table, stats = maps.build_pairs(docs_a, docs_b)
    hello = table[table["doc_id"] == "hello"]
    assert hello["pos_src"].tolist() == [2, 2, 3] and hello["pos_rcv"].tolist() == [1, 2, 3]
    assert hello["row_src"].tolist() == [3, 3, 4] and hello["row_rcv"].tolist() == [1, 2, 3]
    assert hello["exact"].tolist() == [True, False, True]
    first = table[table["doc_id"] == "first"]
    assert first["pos_src"].tolist() == [2] and first["row_src"].tolist() == [1] and first["row_rcv"].tolist() == [0]
    assert stats["web"]["fit"] == {"docs": 2, "positions": 4, "paired": 4, "exact": 3, "paired_share": 1.0, "exact_rate": 0.75}


# --------------------------------------------------------------------------- the stage, on a tiny model


@pytest.fixture
def fitted(toy_run_two_classes):
    cfg, model = toy_run_two_classes
    for role in ("A", "B"):
        extract.run(cfg, role, echo=QUIET)
    lines = []
    return cfg, maps.run(cfg, echo=lines.append), lines


def test_fit_end_to_end_on_one_model_in_both_roles(fitted):
    cfg, record, lines = fitted
    assert record["failures"] == [] and set(record["directions"]) == {"A2B", "B2A"}
    assert record["layers"] == {"A": 2, "B": 2} and record["standardize"] == "none"
    part = record["directions"]["A2B"]
    assert part["classes"] == ["web", "code"]
    assert sorted(p.name for p in maps.maps_dir(cfg, "A2B").iterdir()) == [
        "controls.npz", "flex_code.npz", "flex_web.npz", "global.npz", "local_code.npz", "local_web.npz",
        "pairs.parquet", "pooled.npz",
    ]

    # One tokenizer on both sides: every position pairs with itself, exactly.
    index = extract.load_index(cfg, "B")
    pairs = maps.load_pairs(cfg, "A2B")
    assert len(pairs) == len(index) == part["pairs"]["rows"]
    assert (pairs["pos_src"] == pairs["pos_rcv"]).all() and pairs["exact"].all() and pairs["pos_rcv"].min() == 1
    assert (pairs["row_src"] == pairs["row_rcv"]).all()
    assert part["pairs"]["by_class"]["web"]["fit"]["paired_share"] == 1.0
    assert len(maps.load_pairs(cfg, "A2B", "code", "eval")) == int(((index["class"] == "code") & (index["split"] == "eval")).sum())

    # One model on both sides: each rotation is the identity, and ridge wants the smallest penalty.
    web_fit = int(((index["class"] == "web") & (index["split"] == "fit")).sum())
    code_fit = int(((index["class"] == "code") & (index["split"] == "fit")).sum())
    for name, cls in (("global", None), ("pooled", None), ("local", "web"), ("local", "code")):
        rotation = maps.load_map(cfg, "A2B", name, cls)
        assert np.abs(rotation.rotation - np.eye(32)).max() < 1e-4 and abs(rotation.scale - 1) < 1e-5
        assert rotation.orthonormality_error() < 1e-5
    assert np.array_equal(maps.load_map(cfg, "A2B", "local", "web").rotation, maps.load_map(cfg, "A2B", "global").rotation)
    assert part["maps"]["global"]["positions"] == 150 and part["maps"]["global"]["positions_available"] == web_fit
    assert part["maps"]["local"]["code"]["positions"] == code_fit                 # fewer than N: all of them
    assert part["maps"]["pooled"]["positions"] == web_fit + code_fit              # every fit position
    for cls in ("web", "code"):
        search = part["maps"]["flex"][cls]
        assert search["penalty"] == 0.01 and set(search["held_out_mse"]) == {"0.01", "0.1", "1.0", "10.0", "100.0"}
        assert search["held_out_documents"] == (2 if cls == "web" else 1)         # every fifth fit document
        assert search["train_positions"] + search["held_out_positions"] == part["maps"]["local"][cls]["positions"]
        assert maps.load_map(cfg, "A2B", "flex", cls).penalty == 0.01

    # The controls come from every fit position of the receiver, in both classes.
    controls = maps.load_controls(cfg, "A2B")
    fit_states = np.concatenate([np.asarray(extract.load_states(cfg, "B", cls, "fit"), dtype=np.float64) for cls in ("web", "code")])
    assert np.allclose(controls.mean, fit_states.mean(axis=0), atol=1e-5)
    assert part["controls"]["fit_positions"] == web_fit + code_fit
    fit_ids = index[index["split"] == "fit"]["token_id"].to_numpy()
    token = int(np.bincount(fit_ids).argmax())
    expected = (fit_states[fit_ids == token].sum(axis=0) + fit_states.mean(axis=0)) / ((fit_ids == token).sum() + 1)
    assert np.allclose(controls.tokens.lookup([token])[0], expected, atol=1e-5)
    assert np.allclose(controls.tokens.lookup([10**6])[0], controls.mean)         # an id never seen
    assert controls.randrot.orthonormality_error() < 1e-5
    assert np.array_equal(controls.randrot.mu_rcv, maps.load_map(cfg, "A2B", "global").mu_rcv)
    assert not np.allclose(controls.randrot.rotation, np.eye(32), atol=0.1)

    # The M4 check: the map lines held-out states up, and a map fit on shuffled pairs does not.
    held = part["checks"]["held_out_web"]
    assert held["positions"] == int(((index["class"] == "web") & (index["split"] == "validation")).sum())
    assert held["cos_global"] > 0.999 and held["cos_shuffled_fit"] < 0.9 and held["cos_shuffled_targets"] < 0.9
    assert part["checks"]["max_orthonormality_error"] < 1e-5
    assert read_manifest(cfg)["stages"]["fit"]["directions"]["B2A"]["checks"] == record["directions"]["B2A"]["checks"]
    assert any("held-out web cosine" in line for line in lines)


def test_fit_uses_the_same_global_positions_as_the_sweep(toy_run):
    """The sweep and the fit must draw the same fit positions, or the frozen choice describes another map."""
    cfg, _ = toy_run
    chosen = sweep.run(cfg, echo=QUIET)["chosen"]
    for role in ("A", "B"):
        extract.run(cfg, role, echo=QUIET)
    record = maps.run(cfg, echo=QUIET)
    assert record["layers"] == chosen["layers"] and record["settings_from"] == "sweep"
    pairs = maps.load_pairs(cfg, "A2B", "web", "fit")
    keep = select_positions(len(pairs), cfg["map"]["n_fit_positions"], cfg.seed, key=(0, 0))
    src = np.asarray(extract.load_states(cfg, "A", "web", "fit"))[pairs["row_src"].to_numpy()[keep]]
    rcv = np.asarray(extract.load_states(cfg, "B", "web", "fit"))[pairs["row_rcv"].to_numpy()[keep]]
    again = fit_rotation(src, rcv, chosen["standardize"])
    stored = maps.load_map(cfg, "A2B", "global")
    assert np.allclose(stored.rotation, again.rotation, atol=1e-6) and np.allclose(stored.mu_rcv, again.mu_rcv, atol=1e-6)
    assert record["directions"]["A2B"]["maps"]["global"]["positions"] == len(keep) == 150


def test_fit_refuses_states_from_another_layer_or_an_older_sweep(toy_run):
    cfg, _ = toy_run
    with pytest.raises(maps.FitError, match="lir extract --model A"):
        maps.run(cfg, echo=QUIET)                                  # nothing extracted yet
    for role in ("A", "B"):
        extract.run(cfg, role, echo=QUIET)
    maps.run(cfg, echo=QUIET)                                      # fine
    sweep.run(cfg, echo=QUIET)                                     # the sweep now postdates the states
    manifest = read_manifest(cfg)
    assert manifest["stages"]["sweep"]["finished_at"] >= manifest["stages"]["extract_A"]["finished_at"]
    frozen = frozen_settings(cfg)
    stale = manifest["stages"]["extract_A"]["layer"] != frozen["layers"]["A"] or \
        manifest["stages"]["sweep"]["finished_at"] > manifest["stages"]["extract_A"]["finished_at"]
    if stale:                                                      # timestamps have one-second resolution
        with pytest.raises(maps.FitError, match="Rerun `lir extract"):
            maps.run(cfg, echo=QUIET)


def test_check_inputs_names_what_is_stale():
    frozen = {"layers": {"A": 7, "B": 10}, "standardize": "none", "from": "sweep", "stale": False}
    stages = {
        "corpus": {"finished_at": "2026-12-10T22:00:00+00:00"},
        "sweep": {"finished_at": "2026-12-10T22:30:00+00:00"},
        "extract_A": {"finished_at": "2026-12-10T22:40:00+00:00", "layer": 7},
        "extract_B": {"finished_at": "2026-12-10T22:50:00+00:00", "layer": 10},
    }
    maps.check_inputs(None, {"stages": stages}, frozen)
    with pytest.raises(maps.FitError, match="block 14 and the frozen layer is block 7"):
        maps.check_inputs(None, {"stages": {**stages, "extract_A": {**stages["extract_A"], "layer": 14}}}, frozen)
    with pytest.raises(maps.FitError, match="`lir sweep` ran after model A"):      # after A's states, before B's
        maps.check_inputs(None, {"stages": {**stages, "sweep": {"finished_at": "2026-12-10T22:45:00+00:00"}}}, frozen)
    later_a = {**stages["extract_A"], "finished_at": "2026-12-10T23:00:00+00:00"}
    with pytest.raises(maps.FitError, match="`lir sweep` ran after model B"):
        maps.check_inputs(None, {"stages": {**stages, "extract_A": later_a, "sweep": {"finished_at": "2026-12-10T22:55:00+00:00"}}}, frozen)
    with pytest.raises(maps.FitError, match="`lir corpus` ran after model A"):
        maps.check_inputs(None, {"stages": {**stages, "corpus": {"finished_at": "2026-12-10T22:45:00+00:00"}}}, frozen)
    with pytest.raises(maps.FitError, match="other settings"):
        maps.check_inputs(None, {"stages": stages}, {**frozen, "stale": True})
    with pytest.raises(maps.FitError, match="no states on disk"):
        maps.check_inputs(None, {"stages": {k: v for k, v in stages.items() if k != "extract_B"}}, frozen)


def test_fit_needs_five_fit_documents_for_the_penalty_search(tmp_path, monkeypatch):
    cfg, _ = _toy_run(tmp_path, monkeypatch, {("web", "fit"): 4, ("web", "validation"): 2})
    for role in ("A", "B"):
        extract.run(cfg, role, echo=QUIET)
    with pytest.raises(maps.FitError, match="at least 5"):
        maps.run(cfg, echo=QUIET)


def test_assess_reports_each_failed_check():
    def direction(error=1e-9, cos=(0.6, 0.03, 0.03), penalty=0.1):
        held = dict(zip(("cos_global", "cos_shuffled_fit", "cos_shuffled_targets"), cos)) if cos else {}
        return {"checks": {"max_orthonormality_error": error, "held_out_web": held}, "maps": {"flex": {"web": {"penalty": penalty}}}}

    assert maps.assess({"directions": {"A2B": direction(), "B2A": direction()}}) == []
    failures = maps.assess({"directions": {
        "A2B": direction(error=1e-4), "B2A": direction(cos=(0.02, 0.03, 0.01)), "C": direction(cos=None), "D": direction(penalty=None),
    }})
    assert len(failures) == 4
    assert "orthonormal" in failures[0] and "shuffled" in failures[1] and "no held-out" in failures[2] and "flex" in failures[3]


# --------------------------------------------------------------------------- M4 acceptance, on the real models


@pytest.fixture(scope="module", params=["A2B", "B2A"])
def real_fit(request):
    cfg = load_config(REPO_CONFIG)
    path = cfg.run_dir / "manifest.json"
    stages = json.loads(path.read_text()).get("stages", {}) if path.is_file() else {}
    if "fit" not in stages or request.param not in stages["fit"]["directions"]:
        pytest.skip("run `lir fit` first")
    return cfg, request.param, stages["fit"], stages["fit"]["directions"][request.param]


def test_accept_every_rotation_is_orthonormal(real_fit):
    cfg, direction, record, part = real_fit
    rotations = {"global": maps.load_map(cfg, direction, "global"), "pooled": maps.load_map(cfg, direction, "pooled"),
                 "randrot": maps.load_controls(cfg, direction).randrot}
    rotations.update({f"local_{cls}": maps.load_map(cfg, direction, "local", cls) for cls in part["classes"]})
    assert len(rotations) == 3 + len(cfg["corpus"]["classes"])
    for name, rotation in rotations.items():
        assert rotation.orthonormality_error() <= 1e-5, name            # on the arrays as stored
    assert part["checks"]["max_orthonormality_error"] <= 1e-5
    assert np.array_equal(rotations["local_web"].rotation, rotations["global"].rotation)


def test_accept_global_cosine_beats_the_shuffled_pairing_null(real_fit):
    cfg, direction, record, part = real_fit
    held = part["checks"]["held_out_web"]
    assert all(np.isfinite(held[k]) for k in ("cos_global", "cos_shuffled_fit", "cos_shuffled_targets"))
    assert held["cos_global"] > held["cos_shuffled_fit"] and held["cos_global"] > held["cos_shuffled_targets"]
    # The logged cosine follows from the files: the stored map, the stored pairs and the stored states.
    src, rcv = maps.DIRECTIONS[direction]
    pairs = maps.load_pairs(cfg, direction, "web", "validation")
    assert len(pairs) == held["positions"]
    translated = maps.load_map(cfg, direction, "global").apply(
        np.asarray(extract.load_states(cfg, src, "web", "validation"))[pairs["row_src"].to_numpy()]
    )
    own = np.asarray(extract.load_states(cfg, rcv, "web", "validation"))[pairs["row_rcv"].to_numpy()]
    again = maps._centered_cosine(translated, own, maps.load_controls(cfg, direction).mean)
    assert abs(again - held["cos_global"]) < 1e-4


def test_accept_flex_penalty_is_logged_for_each_class(real_fit):
    cfg, direction, record, part = real_fit
    grid = [float(x) for x in cfg["map"]["ridge_lambdas"]]
    assert part["classes"] == list(cfg["corpus"]["classes"])
    assert set(part["maps"]["flex"]) == set(cfg["corpus"]["classes"])        # the manifest sorts its keys
    for cls, search in part["maps"]["flex"].items():
        assert search["penalty"] in grid and set(search["held_out_mse"]) == {str(x) for x in grid}
        assert search["penalty"] == min(grid, key=lambda x: search["held_out_mse"][str(x)])
        assert search["held_out_documents"] == cfg["corpus"]["fit_docs"] // 5
        assert maps.load_map(cfg, direction, "flex", cls).penalty == search["penalty"]


def test_accept_the_maps_were_fit_on_the_positions_the_spec_names(real_fit):
    cfg, direction, record, part = real_fit
    wanted = cfg["map"]["n_fit_positions"]
    pairs = maps.load_pairs(cfg, direction)
    assert len(pairs) == part["pairs"]["rows"] and pairs["pos_src"].min() >= 1 and pairs["pos_rcv"].min() >= 1
    fit_counts = pairs[pairs["split"] == "fit"].groupby("class", sort=False).size()
    for cls, local in part["maps"]["local"].items():
        assert local["positions_available"] == fit_counts[cls]
        assert local["positions"] == min(wanted, fit_counts[cls])                   # up to N from the class
    assert part["maps"]["global"] == part["maps"]["local"]["web"]                   # N positions from web fit documents
    assert part["maps"]["pooled"]["positions"] == int(fit_counts.sum())             # every fit position
    frozen = frozen_settings(cfg)
    assert record["layers"] == frozen["layers"] and record["standardize"] == frozen["standardize"] and not frozen["stale"]
    assert record["failures"] == []
    for by_split in part["pairs"]["by_class"].values():
        for cell in by_split.values():
            assert cell["paired_share"] > 0.95
