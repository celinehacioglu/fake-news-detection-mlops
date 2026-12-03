import hashlib

import pytest

from fakenews.data import ingest


def test_md5sum_matches_hashlib(tmp_path):
    path = tmp_path / "file.bin"
    path.write_bytes(b"fake news" * 1000)
    assert ingest.md5sum(path) == hashlib.md5(b"fake news" * 1000).hexdigest()


def test_verified_copy_is_not_downloaded_again(tmp_path, monkeypatch):
    path = tmp_path / "data.csv"
    path.write_text("already here")
    monkeypatch.setattr(ingest, "download", lambda *_: pytest.fail("download was called"))
    assert ingest.fetch_verified("https://example.org/x", path, ingest.md5sum(path)) == path


def test_checksum_mismatch_stops_the_pipeline(tmp_path, monkeypatch):
    path = tmp_path / "data.csv"
    monkeypatch.setattr(
        ingest, "download", lambda _, destination: destination.write_text("tampered")
    )
    with pytest.raises(ValueError, match="Checksum mismatch"):
        ingest.fetch_verified("https://example.org/x", path, "0" * 32)
