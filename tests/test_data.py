import numpy as np

from visionid.data import assert_disjoint, closed_set_split, open_set_split


def _labels():
    return np.repeat(np.arange(40), 10)


def test_closed_split_sizes_and_no_overlap():
    y = _labels()
    s = closed_set_split(y)
    assert len(s["train"]) == 240 and len(s["val"]) == 80 and len(s["test"]) == 80
    assert_disjoint(s["train"], s["val"], s["test"])


def test_every_person_in_every_closed_set():
    y = _labels()
    s = closed_set_split(y)
    for name in ("train", "val", "test"):
        assert len(np.unique(y[s[name]])) == 40


def test_open_set_unknown_never_in_training():
    y = _labels()
    s = open_set_split(y)
    train_people = set(y[s["train"]])
    assert train_people.isdisjoint(set(y[s["unknown_val"]]))
    assert train_people.isdisjoint(set(y[s["unknown_test"]]))
    assert set(y[s["unknown_val"]]).isdisjoint(set(y[s["unknown_test"]]))


def test_split_is_reproducible():
    y = _labels()
    a, b = closed_set_split(y), closed_set_split(y)
    assert np.array_equal(a["train"], b["train"])
