import hashlib
import zipfile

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


def test_file_is_extracted_from_a_downloaded_archive(tmp_path, monkeypatch):
    def fake_download(_, destination):
        with zipfile.ZipFile(destination, "w") as zf:
            zf.writestr("data.csv", "title,text,label")

    monkeypatch.setattr(ingest, "download", fake_download)
    path = tmp_path / "data.csv"
    expected = hashlib.md5(b"title,text,label").hexdigest()
    ingest.fetch_verified("https://example.org/x", path, expected, member="data.csv")
    assert path.read_text() == "title,text,label"
    assert not path.with_suffix(".zip").exists()
