from tvd.tracker import CentroidTracker


def test_moving_vehicle_keeps_its_id():
    tracker = CentroidTracker()
    ids = {tracker.update([(100, 300 - 5 * i, 40, 70)])[0].id for i in range(20)}
    assert ids == {1}


def test_path_records_centroids():
    tracker = CentroidTracker()
    tracker.update([(100, 300, 40, 70)])
    track = tracker.update([(100, 290, 40, 70)])[0]
    assert list(track.path) == [(120.0, 335.0), (120.0, 325.0)]


def test_two_vehicles_side_by_side_stay_apart():
    tracker = CentroidTracker()
    for i in range(10):
        tracks = tracker.update([(100, 300 - 4 * i, 40, 70), (220, 300 - 5 * i, 40, 70)])
    by_x = sorted(tracks, key=lambda t: t.box[0])
    assert [t.id for t in by_x] == [1, 2]


def test_far_jump_is_a_new_vehicle():
    tracker = CentroidTracker(max_distance=80)
    first = tracker.update([(100, 300, 40, 70)])[0]
    second = tracker.update([(400, 50, 40, 70)])[0]
    assert second.id != first.id


def test_track_survives_short_gaps_then_expires():
    tracker = CentroidTracker(max_missed=3)
    tracker.update([(100, 300, 40, 70)])
    for _ in range(3):
        assert tracker.update([]) == []
    assert tracker.update([(100, 296, 40, 70)])[0].id == 1  # matched again after the gap

    for _ in range(4):
        tracker.update([])
    assert tracker.tracks == {}
