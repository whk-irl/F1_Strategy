"""As-of preparation must never consume future race information."""

import json
from datetime import UTC, datetime, timedelta

import pytest
from services.live.race_preparation import (
    SessionMetadata,
    completed_pre_race_sessions,
    completed_timed_laps,
    load_preparation,
    next_race,
    prepare_next_race,
)


def session(key, name, start, end, meeting=10, cancelled=False):
    return SessionMetadata(
        session_key=key,
        meeting_key=meeting,
        year=int(start[:4]),
        session_name=name,
        date_start=start,
        date_end=end,
        is_cancelled=cancelled,
        location="Yas Island",
    )


def test_next_race_uses_utc_start_and_skips_cancelled_and_started():
    rows = [
        session(1, "Race", "2026-12-05T10:00:00Z", "2026-12-05T12:00:00Z"),
        session(2, "Race", "2026-12-06T14:00:00+04:00", "2026-12-06T16:00:00+04:00"),
        session(3, "Race", "2026-12-05T13:00:00Z", "2026-12-05T15:00:00Z", cancelled=True),
    ]
    assert next_race(rows, datetime(2026, 12, 5, 11, tzinfo=UTC)).session_key == 2
    with pytest.raises(ValueError, match="timezone"):
        next_race(rows, datetime(2026, 12, 5, 11))


def test_pre_race_sessions_require_completed_same_weekend():
    race = session(5, "Race", "2026-12-06T13:00:00Z", "2026-12-06T15:00:00Z")
    rows = [
        session(1, "Practice 1", "2026-12-04T10:00:00Z", "2026-12-04T11:00:00Z"),
        session(2, "Qualifying", "2026-12-05T13:00:00Z", "2026-12-05T14:00:00Z"),
        session(3, "Practice 2", "2026-12-04T13:00:00Z", "2026-12-04T14:00:00Z", meeting=11),
    ]
    assert [
        x.session_key
        for x in completed_pre_race_sessions(rows, race, datetime(2026, 12, 5, 13, 30, tzinfo=UTC))
    ] == [1]


def test_pace_rejects_future_and_incomplete_laps():
    practice = session(1, "Practice 1", "2026-12-04T10:00:00Z", "2026-12-04T11:00:00Z")
    cutoff = datetime(2026, 12, 4, 11, tzinfo=UTC)
    clean = {"driver_number": 1, "date_start": "2026-12-04T10:01:00Z", "lap_duration": 90}
    records = [
        clean,
        {**clean, "date_start": "2026-12-04T10:59:00Z"},
        {**clean, "lap_duration": None},
        {**clean, "is_pit_out_lap": True},
    ]
    assert completed_timed_laps(records, practice, cutoff) == [clean]
    with pytest.raises(ValueError, match="completed pre-race"):
        completed_timed_laps(records, practice, datetime(2026, 12, 4, 10, 30, tzinfo=UTC))


def test_preparation_never_requests_target_laps_or_results(tmp_path):
    rows = [
        session(1, "Practice 1", "2026-12-04T10:00:00Z", "2026-12-04T11:00:00Z"),
        session(2, "Qualifying", "2026-12-05T13:00:00Z", "2026-12-05T14:00:00Z"),
        session(3, "Race", "2026-12-06T13:00:00Z", "2026-12-06T15:00:00Z"),
    ]
    calls = []

    class Feed:
        def get(self, endpoint, params, **kwargs):
            calls.append((endpoint, params))
            if endpoint == "sessions":
                return [x.model_dump(mode="json") for x in rows] if params["year"] == 2026 else []
            assert endpoint == "laps"
            assert params["session_key"] == 1
            return [{"driver_number": 1, "date_start": "2026-12-04T10:01:00Z", "lap_duration": 90}]

    result = prepare_next_race(
        Feed(),
        tmp_path / "next",
        datetime(2026, 12, 5, 12, tzinfo=UTC),
        include_pace=True,
        race_laps=58,
        distance_source="https://www.formula1.com/en/racing/2026/united-arab-emirates",
    )
    assert result.target.session_key == 3
    assert result.circuit_reference_round == 24
    assert result.completed_sessions[0].driver_pace[0].best_lap_s == 90
    assert result.target_race_laps_or_results_requested is False
    assert calls == [
        ("sessions", {"year": 2026}),
        ("sessions", {"year": 2027}),
        ("laps", {"session_key": 1}),
    ]
    with pytest.raises(FileExistsError):
        prepare_next_race(Feed(), tmp_path / "next", datetime(2026, 12, 5, 12, tzinfo=UTC))


@pytest.fixture
def preparation_snapshot(tmp_path):
    rows = [
        session(1, "Practice 1", "2026-12-04T10:00:00Z", "2026-12-04T11:00:00Z"),
        session(2, "Race", "2026-12-06T13:00:00Z", "2026-12-06T15:00:00Z"),
    ]

    class Feed:
        def get(self, endpoint, params, **kwargs):
            if endpoint == "sessions":
                return [x.model_dump(mode="json") for x in rows] if params["year"] == 2026 else []
            assert endpoint == "laps"
            assert params["session_key"] == 1
            return [{"driver_number": 1, "date_start": "2026-12-04T10:01:00Z", "lap_duration": 90}]

    root = tmp_path / "snapshot"
    prepare_next_race(Feed(), root, datetime(2026, 12, 5, 12, tzinfo=UTC), include_pace=True)
    return root


def test_loader_verifies_timing_and_summaries(preparation_snapshot):
    root = preparation_snapshot
    result = load_preparation(root)
    assert result.target.session_key == 2
    assert result.completed_sessions[0].timed_laps == 1
    path = root / result.completed_sessions[0].laps_file
    path.write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError, match="checksum"):
        load_preparation(root)


@pytest.mark.parametrize(
    ("field", "value", "reason"),
    [
        ("calendar_file", "../outside.json", "escapes"),
        ("target_race_laps_or_results_requested", True, "unsupported"),
        ("race_laps", 0, "greater than or equal"),
    ],
)
def test_loader_rejects_unsafe_manifest(preparation_snapshot, field, value, reason):
    path = preparation_snapshot / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest[field] = value
    path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match=reason):
        load_preparation(preparation_snapshot)


def test_loader_rejects_future_cutoff_and_incomplete_session(preparation_snapshot):
    path = preparation_snapshot / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    original = dict(manifest)
    manifest["as_of_utc"] = (datetime.now(UTC) + timedelta(days=1)).isoformat()
    path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="cutoff is in the future"):
        load_preparation(preparation_snapshot)
    manifest = original
    manifest["completed_sessions"][0]["metadata"]["date_end"] = "2026-12-05T13:00:00Z"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="completed pre-race calendar"):
        load_preparation(preparation_snapshot)
