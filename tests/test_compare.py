import numpy as np
import pytest

from cuda_anything.compare import Stats, Tolerance, compare


def test_identical_values_match():
    value = {"a": np.arange(6.0).reshape(2, 3), "b": (1, "x", None, True), "c": [np.float32(1.5)]}
    assert compare(value, {"a": np.arange(6.0).reshape(2, 3), "b": (1, "x", None, True), "c": [np.float32(1.5)]}) == []


def test_float64_small_error_passes_large_error_fails():
    expected = np.linspace(1.0, 2.0, 1000)
    assert compare(expected, expected * (1 + 1e-12)) == []
    (diff,) = compare(expected, expected * (1 + 1e-6))
    assert diff.reason == "values differ beyond tolerance"
    assert "1000 of 1000" in diff.detail


def test_float32_gets_a_looser_default_than_float64():
    expected = np.linspace(1.0, 2.0, 100, dtype=np.float32)
    nudged = (expected * np.float32(1 + 2e-6)).astype(np.float32)
    assert compare(expected, nudged) == []
    assert compare(expected.astype(np.float64), nudged.astype(np.float64)) != []


def test_integers_and_bools_must_match_exactly():
    (diff,) = compare(np.array([1, 2, 3]), np.array([1, 2, 4]))
    assert diff.reason == "values differ" and "index (2,)" in diff.detail
    assert compare(np.array([True, False]), np.array([True, True])) != []


def test_dtype_and_shape_are_part_of_the_answer():
    assert compare(np.zeros(3, dtype=np.float64), np.zeros(3, dtype=np.float32))[0].reason == "dtype differs"
    assert compare(np.zeros((3, 1)), np.zeros(3))[0].reason == "shape differs"


def test_nan_and_infinity_positions_must_match():
    expected = np.array([1.0, np.nan, np.inf, -np.inf])
    assert compare(expected, expected.copy()) == []
    assert compare(expected, np.array([1.0, 2.0, np.inf, -np.inf]))[0].reason == "NaN positions differ"
    assert compare(expected, np.array([1.0, np.nan, -np.inf, np.inf]))[0].reason.startswith("infinity")


def test_device_arrays_are_rejected_with_a_clear_message():
    class FakeGpuArray:
        __cuda_array_interface__ = {}

    (diff,) = compare(np.zeros(3), FakeGpuArray())
    assert "device array" in diff.reason
    assert "host data" in diff.detail


def test_structure_differences_are_reported_with_a_path():
    (diff,) = compare({"k": [1, (2.0, 3.0)]}, {"k": [1, (2.0, 3.5)]})
    assert diff.where == "result['k'][1][1]"
    assert compare((1, 2), [1, 2])[0].reason == "type differs"
    assert compare({"a": 1}, {"b": 1})[0].reason == "keys differ"


def test_python_float_does_not_accept_a_narrower_numpy_scalar():
    assert compare(1.0, np.float64(1.0)) == []
    assert compare(1.0, np.float32(1.0))[0].reason == "type differs"
    assert compare(1, True)[0].reason == "type differs"


def test_explicit_tolerance_overrides_defaults():
    expected = np.array([1.0])
    assert compare(expected, np.array([1.001]), Tolerance(rtol=1e-2)) == []


def test_stats_track_the_largest_error_even_when_passing():
    stats = Stats()
    compare(np.array([1.0, 2.0]), np.array([1.0, 2.0 + 2e-12]), stats=stats)
    assert stats.floats == 2 and 0 < stats.max_abs < 1e-11


def test_unknown_objects_never_pass_silently():
    class Opaque:
        __slots__ = ()

        def __eq__(self, other):
            return NotImplemented

    assert compare(Opaque(), Opaque())[0].reason in ("cannot compare", "values differ")


class _Model:
    def __init__(self, seed):
        self.weights = np.arange(4.0)
        self.rng = np.random.RandomState(seed)
        self.gen = np.random.default_rng(seed)
        self.step = self._step
        self.kernel = np.exp

    def _step(self):
        return 1


def test_objects_with_bound_methods_and_random_state_compare_by_content():
    import copy

    a = _Model(3)
    b = copy.deepcopy(a)
    assert compare(a, b) == []
    b.rng.random_sample()
    (diff,) = compare(a, b)[:1]
    assert "random state" in diff.where
    c = copy.deepcopy(a)
    c.weights[2] = 9.0
    assert compare(a, c)[0].where.endswith("['weights']")
    d = copy.deepcopy(a)
    d.gen.random()
    assert any("random state" in item.where for item in compare(a, d))


def test_tolerance_requires_finite_nonnegative_bounds():
    for invalid in [float("nan"), float("inf"), -0.1]:
        for field in ("atol", "rtol"):
            with pytest.raises(ValueError, match=field):
                Tolerance(**{field: invalid})
    assert Tolerance(rtol=0, atol=0).for_itemsize(8) == (0, 0)


def test_masked_array_fill_value_survives_export():
    reference = np.ma.array([1, 2], mask=[False, True], fill_value=-999)
    candidate = np.ma.array([1, 9], mask=reference.mask, fill_value=0)
    assert reference.filled().tolist() == [1, -999]
    assert candidate.filled().tolist() == [1, 0]
    assert compare(reference, candidate)[0].where == "result.fill_value"
    candidate.fill_value = reference.fill_value
    assert compare(reference, candidate) == []


def test_nan_fill_values_match():
    values = np.ma.array([1.0], mask=[True], fill_value=np.nan)
    assert compare(values, values.copy()) == []
