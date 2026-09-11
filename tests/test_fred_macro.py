from datetime import date, datetime, timezone

import requests

import lumibot.macro.fred as fred_module
from lumibot.macro import FREDMacroData


class _Response:
    def __init__(self, *, payload=None, text=""):
        self._payload = payload
        self.text = text

    def raise_for_status(self):
        return None

    def json(self):
        return self._payload


class _Strategy:
    def get_datetime(self):
        return datetime(2025, 1, 15, tzinfo=timezone.utc)


def test_fred_data_requires_api_key(monkeypatch, tmp_path):
    monkeypatch.delenv("FRED_API_KEY", raising=False)
    fred = FREDMacroData(_Strategy(), cache_dir=tmp_path, min_request_interval_seconds=0)

    try:
        fred.get_series("DGS10")
    except ValueError as exc:
        assert "FRED_API_KEY is required" in str(exc)
    else:
        raise AssertionError("FRED macro data should require FRED_API_KEY")

    catalog = fred.list_series(category="rates")
    assert any(row["series_id"] == "DGS10" for row in catalog["series"])


def test_fred_api_mode_uses_vintage_params_and_filters_future_observations(monkeypatch, tmp_path):
    calls = []

    def fake_get(url, **kwargs):
        calls.append((url, kwargs))
        return _Response(
            payload={
                "observations": [
                    {
                        "date": "2024-12-01",
                        "value": "4.1",
                        "realtime_start": "2025-01-15",
                        "realtime_end": "2025-01-15",
                    },
                    {
                        "date": "2025-01-15",
                        "value": "4.3",
                        "realtime_start": "2025-01-15",
                        "realtime_end": "2025-01-15",
                    },
                    {
                        "date": "2025-01-16",
                        "value": "4.4",
                        "realtime_start": "2025-01-15",
                        "realtime_end": "2025-01-15",
                    },
                ]
            }
        )

    monkeypatch.setenv("FRED_API_KEY", "test-key")
    monkeypatch.setattr("lumibot.macro.fred.requests.get", fake_get)
    fred = FREDMacroData(_Strategy(), cache_dir=tmp_path, min_request_interval_seconds=0)

    result = fred.get_series("DGS10", start="2024-01-01")
    assert result["source"] == "fred_api"
    assert result["point_in_time_safe"] is True
    assert result["uses_revised_data"] is False
    assert [row["date"] for row in result["observations"]] == ["2024-12-01", "2025-01-15"]

    params = calls[0][1]["params"]
    assert params["api_key"] == "test-key"
    assert params["realtime_start"] == "2025-01-15"
    assert params["realtime_end"] == "2025-01-15"
    assert params["observation_end"] == "2025-01-15"


def test_fred_default_as_of_clamps_to_fred_realtime_today(monkeypatch, tmp_path):
    calls = []

    class StrategyAfterUtcMidnight:
        def get_datetime(self):
            return datetime(2026, 5, 23, 1, 30, tzinfo=timezone.utc)

    def fake_get(url, **kwargs):
        calls.append((url, kwargs))
        return _Response(
            payload={
                "observations": [
                    {
                        "date": "2026-05-21",
                        "value": "4.57",
                        "realtime_start": "2026-05-22",
                        "realtime_end": "2026-05-22",
                    }
                ]
            }
        )

    monkeypatch.setenv("FRED_API_KEY", "test-key")
    monkeypatch.setattr(fred_module, "_fred_realtime_today", lambda: date(2026, 5, 22))
    monkeypatch.setattr("lumibot.macro.fred.requests.get", fake_get)
    fred = FREDMacroData(StrategyAfterUtcMidnight(), cache_dir=tmp_path, min_request_interval_seconds=0)

    result = fred.get_series("DGS10")

    assert result["as_of"] == "2026-05-22"
    params = calls[0][1]["params"]
    assert params["realtime_start"] == "2026-05-22"
    assert params["realtime_end"] == "2026-05-22"
    assert params["observation_end"] == "2026-05-22"


def test_fred_snapshot_reports_per_series_errors(monkeypatch, tmp_path):
    monkeypatch.delenv("FRED_API_KEY", raising=False)
    fred = FREDMacroData(_Strategy(), cache_dir=tmp_path, min_request_interval_seconds=0)

    result = fred.get_snapshot(["NOT_A_CURATED_SERIES"])
    assert result["values"] == {}
    assert "NOT_A_CURATED_SERIES" in result["errors"]


def test_fred_snapshot_accepts_json_encoded_series_list_from_agent(monkeypatch, tmp_path):
    """Agent providers sometimes serialize a JSON array into the string-typed union branch.

    Treating that value as comma-separated text leaves brackets/quotes on the first and last IDs,
    causing avoidable FRED 400s. This is a newly observed live-agent input shape, not a change to
    the established list and comma-separated-string contract above.
    """
    fred = FREDMacroData(_Strategy(), cache_dir=tmp_path, api_key="test-key", min_request_interval_seconds=0)
    seen = []

    def fake_latest(series_id, *, as_of=None):
        seen.append(series_id)
        return {"latest": {"date": "2025-01-15", "value": "4.0"}}

    monkeypatch.setattr(fred, "get_latest", fake_latest)
    result = fred.get_snapshot('["FEDFUNDS", "DGS10", "CPIAUCSL"]')

    assert seen == ["FEDFUNDS", "DGS10", "CPIAUCSL"]
    assert set(result["values"]) == {"FEDFUNDS", "DGS10", "CPIAUCSL"}
    assert result["errors"] == {}


def test_fred_rejects_invalid_series_id_before_network_request(monkeypatch, tmp_path):
    """Malformed IDs must never reach requests, where the credential is attached to the URL."""
    calls = []
    monkeypatch.setattr(fred_module.requests, "get", lambda *args, **kwargs: calls.append((args, kwargs)))
    fred = FREDMacroData(_Strategy(), cache_dir=tmp_path, api_key="test-key", min_request_interval_seconds=0)

    try:
        fred.get_series('["DGS10"]')
    except ValueError as exc:
        assert "series_id" in str(exc)
    else:
        raise AssertionError("Malformed FRED series_id should be rejected")

    assert calls == []


def test_fred_http_errors_redact_api_key(monkeypatch, tmp_path):
    """requests.HTTPError includes response.url verbatim, including FRED's query-string key."""
    secret = "fred-secret-that-must-never-appear"

    def fake_get(url, **kwargs):
        response = requests.Response()
        response.status_code = 400
        response.reason = "Bad Request"
        response.url = f"{url}?series_id=DGS10&api_key={secret}&file_type=json"
        return response

    monkeypatch.setattr(fred_module.requests, "get", fake_get)
    fred = FREDMacroData(_Strategy(), cache_dir=tmp_path, api_key=secret, min_request_interval_seconds=0)

    try:
        fred.get_series("DGS10")
    except Exception as exc:
        message = str(exc)
        assert "HTTP 400" in message
        assert secret not in message
        assert "api_key=" not in message
    else:
        raise AssertionError("HTTP 400 should fail the FRED request")


def test_fred_connection_errors_redact_api_key(monkeypatch, tmp_path):
    """Transport exceptions may also embed the prepared credential-bearing URL."""
    secret = "fred-connection-secret"

    def fake_get(url, **kwargs):
        raise requests.ConnectionError(f"failed {url}?api_key={secret}")

    monkeypatch.setattr(fred_module.requests, "get", fake_get)
    fred = FREDMacroData(_Strategy(), cache_dir=tmp_path, api_key=secret, min_request_interval_seconds=0)

    try:
        fred.get_series("DGS10")
    except Exception as exc:
        message = str(exc)
        assert "ConnectionError" in message
        assert secret not in message
        assert "api_key=" not in message
    else:
        raise AssertionError("Connection failure should fail the FRED request")
