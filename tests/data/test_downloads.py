def test_get_retry_configuration_uses_backoff_for_throttling_and_server_errors():
    from flightdelay.data.downloads import download_session

    with download_session() as session:
        retry = session.get_adapter("https://example.test/data.csv").max_retries
        assert retry.total > 0
        assert retry.backoff_factor > 0
        assert retry.respect_retry_after_header
        assert all(retry.is_retry("GET", status) for status in (429, 500, 502, 503, 504))
        assert not retry.is_retry("POST", 503)
