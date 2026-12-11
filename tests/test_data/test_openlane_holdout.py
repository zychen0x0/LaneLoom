import numpy as np
import pytest

from LaneLoom.datasets.openlane.dataset import OpenLaneDataset


@pytest.mark.parametrize('count', [0, 1, 1000, 100000])
def test_point_shuffle_preserves_order_and_random_state(count):
    dataset = OpenLaneDataset.__new__(OpenLaneDataset)
    dataset.point_cloud_range = None
    dataset.shuffle_points = True
    points = np.arange(count * 5, dtype=np.float32).reshape(count, 5)
    original_state = np.random.get_state()
    try:
        np.random.seed(7)
        expected = points.copy()
        np.random.shuffle(expected)
        expected_state = np.random.get_state()
        np.random.seed(7)
        actual = dataset._process_points(points.copy())
        actual_state = np.random.get_state()
        np.testing.assert_array_equal(actual, expected)
        assert actual_state[0] == expected_state[0]
        np.testing.assert_array_equal(actual_state[1], expected_state[1])
        assert actual_state[2:] == expected_state[2:]
    finally:
        np.random.set_state(original_state)


def test_segment_exclusion_precedes_sample_limits_and_covers_neighbors(tmp_path):
    for segment in ('segment-heldout', 'segment-training'):
        directory = tmp_path / 'training' / segment
        directory.mkdir(parents=True)
        for frame in ('000', '001', '002'):
            (directory / (frame + '.json')).write_text('{}')
    dataset = OpenLaneDataset.__new__(OpenLaneDataset)
    dataset.label_root = tmp_path
    dataset.split = 'training'
    dataset.load_interval = 1
    dataset.excluded_segments = frozenset(['segment-heldout'])
    labels = dataset._load_label_files(max_samples=2)
    assert len(labels) == 2
    assert all(p.parent.name == 'segment-training' for p in labels)
    dataset.excluded_segments = frozenset()
    assert len(dataset._load_label_files()) == 6


def test_bounded_scene_cache_evicts_metadata_without_changing_values():
    dataset = OpenLaneDataset.__new__(OpenLaneDataset)
    dataset.scene_cache_size = 2
    cache = {}
    a, b, c = object(), object(), object()
    assert dataset._cache_scene(cache, 'a', a) is a
    dataset._cache_scene(cache, 'b', b)
    dataset._cache_scene(cache, 'c', c)
    assert set(cache) == {'b', 'c'}
    assert cache['b'] is b and cache['c'] is c
