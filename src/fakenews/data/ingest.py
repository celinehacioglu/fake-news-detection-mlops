# This file is the first step of the project. It downloads the dataset from Kaggle and saves it to
# the computer.
# Once the download is complete, it calculates the file’s MD5 value and compares it to the value in
# "params.yaml".
# If the two don’t match, the file is corrupted or incorrect, and the pipeline stops there.
# If the file has already been downloaded and verified, it does not download it again, saving time.
# Kaggle delivers the dataset as a zip archive, so the CSV file is extracted from it first.
# Even if the download is interrupted, it does not leave a corrupted file behind. External datasets
# are also downloaded in the same way.

import hashlib
import logging
import shutil
import zipfile
from pathlib import Path

import requests
from tqdm import tqdm

from fakenews.config import load_params, resolve

logger = logging.getLogger(__name__)
CHUNK_SIZE = 1024 * 1024


def md5sum(path: Path) -> str:
    digest = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(CHUNK_SIZE), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download(url: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    tmp = destination.with_suffix(destination.suffix + ".part")
    with requests.get(url, stream=True, timeout=60) as response:
        response.raise_for_status()
        total = int(response.headers.get("content-length", 0))
        with (
            open(tmp, "wb") as f,
            tqdm(total=total, unit="B", unit_scale=True, disable=None) as bar,
        ):
            for chunk in response.iter_content(chunk_size=CHUNK_SIZE):
                f.write(chunk)
                bar.update(len(chunk))
    tmp.replace(destination)


def extract_member(archive: Path, member: str, destination: Path) -> None:
    tmp = destination.with_suffix(destination.suffix + ".part")
    with zipfile.ZipFile(archive) as zf, zf.open(member) as source, open(tmp, "wb") as target:
        shutil.copyfileobj(source, target, CHUNK_SIZE)
    tmp.replace(destination)


def fetch_verified(url: str, destination: Path, md5: str, member: str | None = None) -> Path:
    if destination.exists() and md5sum(destination) == md5:
        logger.info("Verified copy already present at %s, skipping download", destination)
        return destination

    logger.info("Downloading %s", url)
    if member is None:
        download(url, destination)
    else:
        archive = destination.with_suffix(".zip")
        download(url, archive)
        extract_member(archive, member, destination)
        archive.unlink()

    checksum = md5sum(destination)
    if checksum != md5:
        raise ValueError(
            f"Checksum mismatch for {destination.name}: expected {md5}, got {checksum}"
        )
    logger.info("Download verified (md5 %s)", checksum)
    return destination


def ingest() -> Path:
    cfg = load_params()["data"]
    return fetch_verified(
        cfg["url"], resolve(cfg["raw_path"]), cfg["md5"], member=cfg["archive_member"]
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    ingest()
