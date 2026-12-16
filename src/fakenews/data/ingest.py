"""Stage 1: download the raw dataset and ensure that we've got the right file."""

import hashlib
import logging
from pathlib import Path

import requests
from tqdm import tqdm

from fakenews.config import load_params, resolve

logger = logging.getLogger(__name__)
CHUNK_SIZE = 1024 * 1024  # 1 MB


def md5sum(path: Path) -> str:
    """MD5 checksum of a file, read in chunks so that the entire file doesn't have to fit in
    memory.
    """
    digest = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(CHUNK_SIZE), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download(url: str, destination: Path) -> None:
    """Stream a file to disk.

    It goes via a temp file so if the download fails half way through there's no broken dataset
    sitting around.
    """
    destination.parent.mkdir(parents=True, exist_ok=True)
    tmp = destination.with_suffix(destination.suffix + ".part")
    with requests.get(url, stream=True, timeout=60) as response:
        response.raise_for_status()
        total = int(response.headers.get("content-length", 0))
        # disable=None turns the progress bar off when we are not in a terminal (log files, CI)
        with (
            open(tmp, "wb") as f,
            tqdm(total=total, unit="B", unit_scale=True, disable=None) as bar,
        ):
            for chunk in response.iter_content(chunk_size=CHUNK_SIZE):
                f.write(chunk)
                bar.update(len(chunk))
    tmp.replace(destination)


def fetch_verified(url: str, destination: Path, md5: str) -> Path:
    """Download a file (skip if a verified copy is already present) and compare it against the
    expected checksum.

    All the downloads in the pipeline pass through here. If the source file has changed or is
    corrupt the run will stop at this point.
    """
    if destination.exists() and md5sum(destination) == md5:
        logger.info("Verified copy already present at %s, skipping download", destination)
        return destination

    logger.info("Downloading %s", url)
    download(url, destination)

    checksum = md5sum(destination)
    if checksum != md5:
        raise ValueError(
            f"Checksum mismatch for {destination.name}: expected {md5}, got {checksum}"
        )
    logger.info("Download verified (md5 %s)", checksum)
    return destination


def ingest() -> Path:
    """Download the raw training corpus."""
    cfg = load_params()["data"]
    return fetch_verified(cfg["url"], resolve(cfg["raw_path"]), cfg["md5"])


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    ingest()
