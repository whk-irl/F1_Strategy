"""Optional empty feeds must not hide missing required sprint data."""

import pytest
import requests
from services.ingestion.acquire_sprints import fetch_endpoint


class EmptyClient:
    def get(self, endpoint, **kwargs):
        response = requests.Response()
        response.status_code = 404
        raise requests.HTTPError("No records", response=response)


def test_missing_optional_feed_is_empty_but_required_feed_fails():
    client = EmptyClient()
    assert fetch_endpoint(client, "pit", 123) == []
    with pytest.raises(requests.HTTPError, match="No records"):
        fetch_endpoint(client, "laps", 123)
