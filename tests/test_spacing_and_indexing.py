import numpy as np
import pandas as pd
import pytest

from DeepSlice.coord_post_processing import spacing_and_indexing
from DeepSlice.coord_post_processing.depth_estimation import (
    calculate_brain_center_depths,
)


def coronal_sections(depths):
    """Flat coronal sections sitting at the given depths, numbered in that order."""
    return pd.DataFrame(
        {
            "nr": np.arange(1, len(depths) + 1),
            "ox": 456.0,
            "oy": np.array(depths, dtype=float),
            "oz": 320.0,
            "ux": -456.0,
            "uy": 0.0,
            "uz": 0.0,
            "vx": 0.0,
            "vy": 0.0,
            "vz": -320.0,
        }
    )


def test_trim_mean_keeps_the_first_value():
    assert spacing_and_indexing.trim_mean(np.array([5.0]), 10) == 5.0
    assert spacing_and_indexing.trim_mean(np.array([1.0, 2.0, 6.0]), 10) == 3.0
    # 10 percent of 20 values is one from each end
    assert spacing_and_indexing.trim_mean(np.arange(20.0), 10) == 9.5


@pytest.mark.parametrize(
    "depths, direction",
    [
        ([100.0, 200.0], "rostro-caudal"),
        ([200.0, 100.0], "caudal-rostro"),
        ([100.0, 300.0, 290.0], "rostro-caudal"),
    ],
)
def test_direction_of_indexing_for_two_or_three_sections(depths, direction):
    found = spacing_and_indexing.determine_direction_of_indexing(np.array(depths))
    assert found == direction


def test_enforce_section_ordering_keeps_two_ordered_sections():
    predictions = coronal_sections([100.0, 200.0])
    before = calculate_brain_center_depths(predictions)
    ordered = spacing_and_indexing.enforce_section_ordering(predictions)
    assert calculate_brain_center_depths(ordered) == pytest.approx(before)
