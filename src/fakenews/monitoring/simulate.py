"""Send a file of articles to the running API to simulate live traffic.

This file is designed to test the drift monitor under real world conditions.
It selects 300 news articles at random from a file and sends them one by one to the running API.
The API keeps a record of predictions for each news article, creating a real world log that the
drift monitor can analyze.
Finally, it shows how many news articles were accepted and how many were rejected.
For example, this demonstrates whether the monitor triggers an alert when GossipCop news stories are
sent.

"""

import argparse
import logging
import os

import pandas as pd
import requests

from fakenews.config import resolve

logger = logging.getLogger(__name__)


def replay(articles: pd.DataFrame, api_url: str) -> dict[str, int]:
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
