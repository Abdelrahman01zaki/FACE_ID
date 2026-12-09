import numpy as np

from visionid.data import open_set_split
from visionid.orl import CROP_MARGIN, SPLIT_SEED, orl_reference
from visionid.preprocessing import preprocess_images


def fake_orl(n_people: int = 40, per_person: int = 10):
    """Random 64x64 'faces' with the ORL layout (40 people x 10 images). No real data."""
    rng = np.random.default_rng(0)
    images = rng.random((n_people * per_person, 64, 64)).astype(np.float32)
    y = np.repeat(np.arange(n_people), per_person)
    return images, y


def test_frozen_values():
    assert CROP_MARGIN == 0.10
    assert SPLIT_SEED == 0


def test_orl_reference_matches_manual_indexing():
    images, y = fake_orl()
    train, unk_val, unk_test = orl_reference(images, y)
    s = open_set_split(y, seed=SPLIT_SEED)
    X = preprocess_images(images)
    assert train.shape == (len(s["train"]), 4096)
    assert unk_val.shape == (len(s["unknown_val"]), 4096)
    assert unk_test.shape == (len(s["unknown_test"]), 4096)
    np.testing.assert_array_equal(train, X[s["train"]])
    np.testing.assert_array_equal(unk_val, X[s["unknown_val"]])
    np.testing.assert_array_equal(unk_test, X[s["unknown_test"]])


def test_unknown_people_are_not_in_train():
    _, y = fake_orl()
    s = open_set_split(y, seed=SPLIT_SEED)
    known = set(y[s["train"]].tolist())
    unk_val = set(y[s["unknown_val"]].tolist())
    unk_test = set(y[s["unknown_test"]].tolist())
    assert not known & unk_val
    assert not known & unk_test
    assert not unk_val & unk_test
