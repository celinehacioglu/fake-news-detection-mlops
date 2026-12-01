"""Text cleaning shared by the training pipeline and the API.

Keeping these rules in one place guarantees that an article sent to the API is
cleaned exactly like the articles the model was trained on. The module depends
only on the standard library, so the API image does not need the pipeline's
dependencies.
"""

import hashlib
import re

# --- Source artefacts in the article body -----------------------------------
TEXT_PATTERNS = [
    # "WASHINGTON (Reuters) - " dateline at the start of an article
    re.compile(r"^.{0,150}?\(Reuters\)\s*[-–—]?\s*"),
    # any remaining agency tag
    re.compile(r"\(Reuters\)"),
    # site-specific openers
    re.compile(r"^21st Century Wire says\s*"),
    # image credits and syndication footers close to the end of an article
    re.compile(r"Featured image.{0,300}$", re.IGNORECASE | re.DOTALL),
    re.compile(r"(Via|Read more|Source):.{0,200}$", re.DOTALL),
    re.compile(r"\(?(Photo|Image)s? by [^.()]{0,80}Getty Images\)?", re.IGNORECASE),
    re.compile(r"Getty Images"),
    # links, embedded tweets and user handles
    re.compile(r"(https?://|www\.)\S+"),
    re.compile(r"pic\.twitter\.com/\S+"),
    re.compile(r"@\w{2,}"),
    re.compile(r"https?:"),
    # author footers such as "Follow him on Twitter and Facebook."
    re.compile(r"(You can )?[Ff]ollow [^.]{0,60}\bon (Twitter|Facebook)[^.]{0,60}\."),
]

# --- Source artefacts in the title ------------------------------------------
TITLE_PATTERNS = [
    # publisher appended to the headline
    re.compile(r"\s[-|]\s(The New York Times|Breitbart)\s*$"),
    # media tags such as [VIDEO] or (IMAGES)
    re.compile(r"[\[(](VIDEO|WATCH|IMAGES?|TWEETS?|AUDIO|DETAILS)[\])]", re.IGNORECASE),
]

WHITESPACE = re.compile(r"\s+")
NON_ALNUM = re.compile(r"[^a-z0-9]+")


def strip_artifacts(value: str, patterns: list[re.Pattern]) -> str:
    """Remove every pattern from a string and normalise whitespace."""
    for pattern in patterns:
        value = pattern.sub(" ", value)
    return WHITESPACE.sub(" ", value).strip()


def fingerprint(value: str) -> str:
    """Hash of the text with case, punctuation and spacing ignored, so that
    trivially different copies of the same article get the same key."""
    return hashlib.md5(NON_ALNUM.sub("", value.lower()).encode()).hexdigest()
