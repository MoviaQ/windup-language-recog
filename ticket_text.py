"""Local text cleanup for support requests and email messages."""

import html
import re

import ftfy

import ticket_patterns as patterns

# Characters that can form a technical identifier (ASCII alphanumerics,
# underscore, Latin-1/Latin Extended-A/B letters). `\w` is deliberately not
# used: in scripts written without spaces (Japanese, Chinese, Thai) a `\w+`
# run spans the whole clause, so one embedded "802.11n" erased the sentence.
_ID = r"[0-9A-Za-z_À-ɏ]"
_TECHNICAL_ID = re.compile(
    rf"(?<!{_ID})(?:(?={_ID}*[A-Za-z])(?={_ID}*\d){_ID}+|{_ID}+_{_ID}+)(?!{_ID})"
)


def normalize_ticket_text(text: str) -> str:
    text = html.unescape(ftfy.fix_text(text))
    text = patterns.CODE_FENCE.sub(" ", text)
    text = patterns.URL_OR_EMAIL.sub(" ", text)
    text = patterns.HTML_TAG.sub(" ", text)
    text = patterns.IPV4.sub(" ", text)
    text = patterns.UUID.sub(" ", text)
    text = patterns.WINDOWS_PATH.sub(" ", text)
    # Remove request numbers, hostnames with digits, and technical identifiers.
    text = _TECHNICAL_ID.sub(" ", text)
    text = patterns.NUMBER_SEQUENCE.sub(" ", text)
    return " ".join(text.split())


def select_request_source(description: str = "") -> str:
    """Raw envelope-stripped request body, newlines preserved.

    Single shared implementation of the structural stripping: service
    headers, system banner, leading From/Von envelope, quoted replies and
    sign-off lines. No normalization, no title fallback, no length cap —
    callers normalize and choose afterwards. Empty input yields "".
    """
    body = ftfy.fix_text(description or "")
    body = patterns.SERVICE_REQUEST_HEADER.sub("", body)
    body = patterns.SYSTEM_BANNER.sub(" ", body)
    if patterns.ENVELOPE_START.match(body):
        separator = patterns.ENVELOPE_SEPARATOR.search(body)
        if separator:
            body = body[separator.end() :]
        else:
            subject = patterns.SUBJECT.search(body)
            if subject:
                greeting = patterns.GREETING.search(body[subject.end() :])
                if greeting:
                    body = body[subject.end() + greeting.start() :]
    # Ignore quoted replies when extracting the original request.
    body = patterns.QUOTED_REPLY.split(body, maxsplit=1)[0]
    body = patterns.SIGN_OFF.split(body, maxsplit=1)[0]
    return body


def has_request_substance(cleaned: str) -> bool:
    """True when cleaned text carries the request (body beats title)."""
    return sum(word.isalpha() for word in cleaned.split()) >= 3 or sum(
        char.isalpha() for char in cleaned
    ) >= 12


def extract_ticket_text(title: str, description: str = "") -> str:
    """Prefer description content after removing system and email headers."""
    body = normalize_ticket_text(select_request_source(description))
    title = normalize_ticket_text(title)
    if has_request_substance(body):
        return body[:2000]
    return title[:2000]
