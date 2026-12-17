"""
The cleaning rules. They remove strings that reveal the publisher, and they are used both
in training and in the API.
"""

import hashlib
import re

TEXT_PATTERNS = [
    # "WASHINGTON (Reuters) - " at the start of an article
    re.compile(r"^.{0,150}?\(Reuters\)\s*[-–—]?\s*"),
    # any other (Reuters) tag
    re.compile(r"\(Reuters\)"),
    # opening line used by one website
    re.compile(r"^21st Century Wire says\s*"),
    # image credits and source notes at the end
    re.compile(r"Featured image.{0,300}$", re.IGNORECASE | re.DOTALL),
    re.compile(r"(Via|Read more|Source):.{0,200}$", re.DOTALL),
    re.compile(r"\(?(Photo|Image)s? by [^.()]{0,80}Getty Images\)?", re.IGNORECASE),
    re.compile(r"Getty Images"),
    # links, tweets and user names
    re.compile(r"(https?://|www\.)\S+"),
    re.compile(r"pic\.\s?twitter\.(\s?com\S*)?"),
    re.compile(r"@\w{2,}"),
    re.compile(r"https?:"),
    # author notes like "Follow him on Twitter"
    re.compile(r"(You can )?[Ff]ollow [^.]{0,60}\bon (Twitter|Facebook)[^.]{0,60}(\.|:|$)"),
    # "Read entire story HERE" and similar
    re.compile(r"(For|Read)( the)? entire story:?( HERE)?\.?", re.IGNORECASE),
]

TITLE_PATTERNS = [
    # publisher name at the end of the headline
    re.compile(r"\s[-|]\s(The New York Times|Breitbart)\s*$"),
    # tags like [VIDEO] or (IMAGES)
    re.compile(r"[\[(](VIDEO|WATCH|IMAGES?|TWEETS?|AUDIO|DETAILS)[\])]", re.IGNORECASE),
]

WHITESPACE = re.compile(r"\s+")
NON_ALNUM = re.compile(r"[^a-z0-9]+")


def strip_artifacts(value: str, patterns: list[re.Pattern]) -> str:

    for pattern in patterns:
        value = pattern.sub(" ", value)
    return WHITESPACE.sub(" ", value).strip()


def normalise(value: str) -> str:

    return NON_ALNUM.sub("", value.lower())


def fingerprint(value: str) -> str:

    return hashlib.md5(normalise(value).encode()).hexdigest()
