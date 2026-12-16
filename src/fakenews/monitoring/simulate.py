"""Send a file of articles to the running API to simulate live traffic.

For each request the API will log a line of monitoring signals. After a replay you'll have a real
batch in the log for the drift monitor to check.

Usage:  python -m fakenews.monitoring.simulate data/external/gossipcop.parquet --rows 300
"""

import argparse
import logging
import os

import pandas as pd
import requests

from fakenews.config import resolve

logger = logging.getLogger(__name__)


def replay(articles: pd.DataFrame, api_url: str) -> dict[str, int]:
    """POST each article to /predict and count what comes back."""
    outcome = {"accepted": 0, "rejected": 0}
    with requests.Session() as session:
        for article in articles.itertuples():
            payload = {"title": article.title, "text": article.text[:100_000]}
            response = session.post(f"{api_url}/predict", json=payload, timeout=30)
            outcome["accepted" if response.status_code == 200 else "rejected"] += 1
    return outcome


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("path", help="parquet file with title and text columns")
    parser.add_argument("--rows", type=int, default=300, help="number of articles to send")
    parser.add_argument("--api-url", default=os.getenv("API_URL", "http://localhost:8000"))
    args = parser.parse_args()

    frame = pd.read_parquet(resolve(args.path))
    sample = frame.sample(n=min(args.rows, len(frame)), random_state=0)
    logger.info("Sending %d articles to %s", len(sample), args.api_url)
    logger.info("Done: %s", replay(sample, args.api_url))
