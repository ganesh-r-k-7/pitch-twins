"""The new logic of the experiments, on tiny random data."""
import numpy as np

from pitchtwins import experiments as ex


def random_counts(n=6):
    return np.random.default_rng(1).integers(0, 4, (n, 3, 16, 24))


def test_mirror_flips_left_right_and_is_an_involution():
    counts = np.zeros((2, 3, 16, 24), int)
    counts[:, 0, 0, 20] = 5  # far left (small y), attacking end
    flipped = ex.mirror(counts, np.array([True, False]))
    assert flipped[0, 0, 15, 20] == 5 and flipped[0, 0, 0, 20] == 0  # x unchanged
    assert np.array_equal(flipped[1], counts[1])
    assert np.array_equal(ex.mirror(flipped, np.array([True, False])), counts)


def test_mirror_to_left_leaves_nobody_leaning_right():
    mirrored, flip = ex.mirror_to_left(random_counts(20))
    assert flip.any() and (ex.lean(mirrored) <= 40 + 1e-9).all()


def test_remove_group_mean():
    x = np.random.default_rng(2).random((7, 4))
    groups = np.array(list("aaabbbb"))
    out = ex.remove_group_mean(x, groups)
    for g in "ab":
        np.testing.assert_allclose(out[groups == g].mean(axis=0), 0, atol=1e-12)


def test_subsample_counts():
    counts = random_counts()[:, 0]
    sizes = np.array([0, 1, 10, 50, 100, 10_000])
    out = ex.subsample(counts, sizes, np.random.default_rng(0))
    assert (out >= 0).all() and (out <= counts).all()
    np.testing.assert_array_equal(out.sum(axis=(1, 2)), np.minimum(sizes, counts.sum(axis=(1, 2))))


def test_own_rank_counts_ties_against():
    assert list(ex.own_rank(np.zeros((3, 3)))) == [3, 3, 3]
    assert list(ex.own_rank(np.eye(3))) == [1, 1, 1]
