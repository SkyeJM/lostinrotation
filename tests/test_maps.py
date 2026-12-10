"""The rotation map and the token table, which the layer sweep needs (M3).

Ridge, the other controls and the M4 acceptance checks on the real maps come
with ``lir fit``.
"""

import numpy as np
import pytest

from lir.maps import fit_rotation, fit_token_table, select_positions


def random_rotation(rng, d):
    q, _ = np.linalg.qr(rng.standard_normal((d, d)))
    return q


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
