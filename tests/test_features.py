"""Features, similarity, evaluation and name search."""
import numpy as np
import pandas as pd
import pytest

from extract_features import split_appearances
from pitchtwins import evaluate, similarity
from pitchtwins.features import count_grids, hog_features, image_features, stats_table
from pitchtwins.store import Store


def events(rows):
    """rows: (player_id, type, x, y)."""
    frame = pd.DataFrame(rows, columns=["player_id", "type", "x", "y"])
    for column in ("end_x", "end_y", "length", "xg"):
        frame[column] = np.nan
    for column in ("completed", "cross", "key_pass", "penalty"):
        frame[column] = False
    return frame


def test_orientation_edges_and_missing_player():
    counts = count_grids(events([(1, "Pass", 0, 0), (1, "Shot", 120, 80), (1, "Pressure", 60, 40)]),
                         [1, 2])
    assert counts.shape == (2, 3, 16, 24)
    assert counts[0, 0, 0, 0] == 1 and counts[0, 1, 0, 0] == 1  # small y stays in row 0
    assert counts[0, 2, 15, 23] == 1  # the far corner is inside the grid
    assert counts[0, 0].sum() == 2  # pressure is not a touch
    assert counts[1].sum() == 0
    for nx, ny in ((12, 8), (48, 32)):
        other = count_grids(events([(1, "Pass", 120, 80)]), [1], nx, ny)
        assert other[0, 0, ny - 1, nx - 1] == 1
        assert np.isfinite(hog_features(other)).all()


def test_penalties_stay_out_of_shot_channel():
    frame = events([(1, "Shot", 108, 40)])
    frame["penalty"] = True
    assert count_grids(frame, [1])[0, 2].sum() == 0
    assert count_grids(frame, [1], penalties=True)[0, 2].sum() == 1
    assert count_grids(frame, [1])[0, 0].sum() == 1  # still a touch


@pytest.mark.parametrize("sigma", [0, 1, 2])
def test_unit_norm_and_zero_channel(sigma):
    counts = np.zeros((2, 3, 16, 24), int)
    counts[0, :2, 3, 4] = 5  # no shots
    features = image_features(counts, sigma=sigma)
    channels = features.reshape(2, 3, -1)
    assert np.isfinite(features).all()
    np.testing.assert_allclose(np.linalg.norm(features, axis=1), [1, 0])
    np.testing.assert_allclose(np.linalg.norm(channels[0], axis=1), [2 ** -0.5, 2 ** -0.5, 0])


def test_stats_per_90_and_zero_passes():
    frame = events([(1, "Pass", 10, 10), (1, "Pass", 10, 10), (2, "Carry", 10, 10)])
    frame.loc[0, "completed"] = True
    frame.loc[0, "end_x"] = 25
    appearances = pd.DataFrame({"player_id": [1, 2], "minutes": [180.0, 90.0]})
    table = stats_table(frame, appearances, [1, 2, 3])
    assert table.loc[1, ["passes", "progressive_passes", "pass_completion"]].tolist() == [1, 0.5, 0.5]
    assert table.loc[2, "pass_completion"] == 0
    assert np.isfinite(table.to_numpy()).all() and (table.loc[3] == 0).all()


def test_self_similarity_is_maximal():
    x = np.random.default_rng(0).random((6, 5))
    for sim in (similarity.cosine_sim(x, x), similarity.neg_euclidean(x, x)):
        assert (sim.argmax(axis=1) == np.arange(6)).all()
    both = similarity.hybrid(sim, similarity.cosine_sim(x, x))
    assert np.isfinite(both).all() and (both.argmax(axis=1) == np.arange(6)).all()


def test_hybrid_self_exclusion():
    sim = np.array([[100.0, 1, 3], [1, 100, 3], [1, 3, 100]])
    out = similarity.hybrid(sim, sim)
    np.testing.assert_allclose(out[0, 1:], [-1, 1])  # self did not enter mean or std
    kept = similarity.hybrid(sim, sim, exclude_self=False)
    np.testing.assert_allclose(kept.mean(axis=1), 0, atol=1e-12)


def test_split_half_alternates_and_ranks():
    appearances = pd.DataFrame({"player_id": [1] * 4, "match_id": [4, 3, 2, 1],
                                "match_date": ["d4", "d3", "d2", "d1"]})
    a, b = split_appearances(appearances)
    assert a["match_id"].tolist() == [1, 3] and b["match_id"].tolist() == [2, 4]
    assert evaluate.split_half(np.eye(20)) == (1.0, 1.0)
    assert evaluate.split_half(np.ones((20, 20))) == (0.0, 0.0)  # ties count against


def test_position_agreement_and_overlap():
    x = np.array([[0.0], [1], [10], [11]])
    sim = similarity.neg_euclidean(x, x)
    assert evaluate.position_agreement(sim, ["a", "a", "b", "b"], k=1) == 1
    assert (evaluate.overlap_at_k(sim, sim, k=1) == 1).all()
    assert evaluate.chance_position(["a", "a", "b", "b"]) == pytest.approx(1 / 3)


def test_find():
    meta = pd.DataFrame({"item_id": ["X-1", "X-2", "X-3"],
                         "name": ["Juanfran", "Juanfran", "Luis Suárez"],
                         "full_name": ["Juan Torres", "Juan Moreno Suárez", "Luis Alberto Suárez Díaz"],
                         "team": ["Atlético", "Levante", "Barcelona"]})
    store = Store(meta, None, None, None, None, {}, None)
    assert store.find("suarez") == 2 == store.find("LUIS SUÁREZ")
    assert store.find("juanfran (levante)") == 1 and store.find("x-1") == 0
    with pytest.raises(ValueError, match=r"Juanfran \(Atlético\)"):
        store.find("Juanfran")
    with pytest.raises(ValueError, match="No player"):
        store.find("Zidane")
