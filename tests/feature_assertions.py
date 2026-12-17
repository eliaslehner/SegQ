"""Numerical checks for the 46 four-mask features."""

import numpy as np

from segq.four_features import INPUTS


def assert_feature_rows_equal(actual, expected):
    # OpenCV computes the gradient in float32. Its last bit can vary even
    # though the boundary means and the final feature matrix use float64.
    edges = np.array([name.startswith(("edge_", "rel_edge_")) for name in INPUTS])
    np.testing.assert_array_equal(actual[..., ~edges], expected[..., ~edges])
    np.testing.assert_allclose(actual[..., edges], expected[..., edges],
                               rtol=np.finfo(np.float32).eps, atol=0, equal_nan=False)
