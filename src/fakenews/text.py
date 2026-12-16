"""Text cleaning used by both the training pipeline and the API.

All the rules are in this one file so that an article going into the API is cleaned in the same
way as the articles the model was trained on. The only import is from the standard library so the
API image doesn't need all the dependencies of the pipeline.
"""

import hashlib
import re

# --- Source artefacts in the article body -----------------------------------
TEXT_PATTERNS = [
    # dateline at the start of an article, e.g. "WASHINGTON (Reuters) - "
    re.compile(r"^.{0,150}?\(Reuters\)\s*[-–—]?\s*"),
    # any agency tag that is still left
    re.compile(r"\(Reuters\)"),
    # openers that only certain sites use
    re.compile(r"^21st Century Wire says\s*"),
    # image credits and syndication footers near the end of an article
    re.compile(r"Featured image.{0,300}$", re.IGNORECASE | re.DOTALL),
    re.compile(r"(Via|Read more|Source):.{0,200}$", re.DOTALL),
    re.compile(r"\(?(Photo|Image)s? by [^.()]{0,80}Getty Images\)?", re.IGNORECASE),
    re.compile(r"Getty Images"),
    # links, embedded tweets and user handles
    re.compile(r"(https?://|www\.)\S+"),
    # embedded tweets, plus the "pic. twitter." bits that earlier link stripping left behind
    re.compile(r"pic\.\s?twitter\.(\s?com\S*)?"),
    re.compile(r"@\w{2,}"),
    re.compile(r"https?:"),
    # author footers, e.g. "Follow him on Twitter and Facebook." or "Follow X on Twitter:"
    re.compile(r"(You can )?[Ff]ollow [^.]{0,60}\bon (Twitter|Facebook)[^.]{0,60}(\.|:|$)"),
    # syndication markers, e.g. "For entire story: ..." or "Read entire story HERE."
    re.compile(r"(For|Read)( the)? entire story:?( HERE)?\.?", re.IGNORECASE),
]

# --- Source artefacts in the title ------------------------------------------
TITLE_PATTERNS = [
    # publisher name stuck on the end of the headline
    re.compile(r"\s[-|]\s(The New York Times|Breitbart)\s*$"),
    # media tags like [VIDEO] or (IMAGES)
    re.compile(r"[\[(](VIDEO|WATCH|IMAGES?|TWEETS?|AUDIO|DETAILS)[\])]", re.IGNORECASE),
]

WHITESPACE = re.compile(r"\s+")
NON_ALNUM = re.compile(r"[^a-z0-9]+")


def strip_artifacts(value: str, patterns: list[re.Pattern]) -> str:
    """Strip all the patterns from a string and tidy up the whitespace."""
    for pattern in patterns:
        value = pattern.sub(" ", value)
    return WHITESPACE.sub(" ", value).strip()


def normalise(value: str) -> str:
    """Convert to lowercase and retain only letters and digits."""
    return NON_ALNUM.sub("", value.lower())


def fingerprint(value: str) -> str:
    """Hash of the normalised text.

    Two copies of an article will have the same key even if they differ in case, punctuation or
    spacing.
    """
    return hashlib.md5(normalise(value).encode()).hexdigest()
