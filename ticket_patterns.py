"""Precompiled patterns for ticket cleanup (hot path).

`normalize_ticket_text` runs for every encode() call, so its regular
expressions are compiled once at import instead of being recompiled (or
looked up in the re module cache) on every call.
"""

import re

# normalize_ticket_text
CODE_FENCE = re.compile(r"```.*?```", re.DOTALL)
URL_OR_EMAIL = re.compile(r"https?://\S+|www\.\S+|[\w.+-]+@[\w.-]+")
HTML_TAG = re.compile(r"<[^>]{0,200}>")
IPV4 = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")
UUID = re.compile(r"\b[a-fA-F0-9]{8}(?:-[a-fA-F0-9]{4}){3}-[a-fA-F0-9]{12}\b")
WINDOWS_PATH = re.compile(r"[A-Za-z]:\\\S+")
NUMBER_SEQUENCE = re.compile(r"\b\d+(?:[.:/-]\d+)*\b")

# select_request_source
SERVICE_REQUEST_HEADER = re.compile(
    r"^\s*Following Service Request.*?Users Comment:\s*", re.DOTALL | re.IGNORECASE
)
SYSTEM_BANNER = re.compile(r"-{5,}\s*System:.*?-{5,}", re.DOTALL | re.IGNORECASE)
ENVELOPE_START = re.compile(r"\s*(?:From|Von):", re.IGNORECASE)
ENVELOPE_SEPARATOR = re.compile(r"\s---\s")
SUBJECT = re.compile(r"\b(?:Subject|Betreff):", re.IGNORECASE)
GREETING = re.compile(
    r"\b(?:Hi|Dear|Hello|Hallo|Guten Morgen|Guten Tag|Ahoj)\b", re.IGNORECASE
)
QUOTED_REPLY = re.compile(r"-{8,}\s*(?=From:|Von:|发件人:)", re.IGNORECASE)
SIGN_OFF = re.compile(
    r"(?<!\w)(?:Best regards|Freundliche Grüße|Mit freundlichen Grüßen|"
    r"Kind regards|Warm Regards|S pozdravem)\b",
    re.IGNORECASE,
)
