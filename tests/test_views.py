"""Shared app logic, on a tiny hand-made store."""
import numpy as np
import pandas as pd

from pitchtwins import views
from pitchtwins.store import Store


def small_store():
    meta = pd.DataFrame({"name": list("abcd"), "team": ["X", "X", "Y", "Y"],
                         "teams": ["X", "X; Y", "Y", "Y"], "group": ["CB", "ST", "CB", "ST"]})
    image = np.array([[4, 3, 2, 1], [3, 4, 2, 1], [1, 2, 4, 3], [1, 2, 3, 4.0]])
    stats = np.array([[4, 1, 2, 3], [3, 4, 2, 1], [1, 2, 4, 3], [1, 2, 3, 4.0]])
    return Store(meta, None, None, None, None, {"image": image, "stats": stats}, None)


def test_filter_uses_every_team_of_a_player():
    store = small_store()
    assert views.filter_items(store) == [0, 1, 2, 3]
    assert views.filter_items(store, teams=["Y"]) == [1, 2, 3]
    assert views.filter_items(store, teams=["Y"], groups=["ST"]) == [1, 3]


def test_compare_marks_the_overlap():
    image, stats, both = views.compare(small_store(), 0, k=2)
    assert list(image["idx"]) == [1, 2] and list(stats["idx"]) == [3, 2] and both == {2}


def test_badges_keep_their_rank_under_a_filter(monkeypatch):
    passed = []
    monkeypatch.setattr(views.grid_generator, "build_grid",
                        lambda store, cells, selected, marks: passed.append(list(marks)) or (None, None))
    store = small_store()
    views.grid_view(store, "original", "image", 0, k=3, groups=["CB"])
    views.grid_view(store, "original", "image", 0, k=1, groups=["CB"])  # the only twin is hidden
    assert passed == [[1, 2, 3], []]
