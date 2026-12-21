from tvd.geometry import orientation, segments_intersect

LINE = ((0, 10), (100, 10))


def test_orientation_sign():
    assert orientation((0, 0), (10, 0), (5, 5)) > 0
    assert orientation((0, 0), (10, 0), (5, -5)) < 0
    assert orientation((0, 0), (10, 0), (5, 0)) == 0


def test_path_crossing_the_line():
    assert segments_intersect((50, 20), (50, 0), *LINE)
    assert segments_intersect((50, 0), (50, 20), *LINE)  # direction does not matter


def test_path_that_stops_short():
    assert not segments_intersect((50, 30), (50, 12), *LINE)


def test_path_beside_the_line():
    assert not segments_intersect((120, 20), (120, 0), *LINE)


def test_touching_counts():
    assert segments_intersect((50, 20), (50, 10), *LINE)
    assert segments_intersect((100, 20), (100, 0), *LINE)  # through the line's endpoint


def test_parallel_and_collinear():
    assert not segments_intersect((0, 12), (100, 12), *LINE)
    assert segments_intersect((90, 10), (150, 10), *LINE)      # overlapping
    assert not segments_intersect((110, 10), (150, 10), *LINE)  # same line, no overlap
