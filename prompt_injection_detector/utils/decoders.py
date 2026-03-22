"""
Encoding decoder sublayer.

Detects and decodes obfuscated payloads within messages:
  - Base64
  - ROT13
  - Unicode escapes (\\uXXXX)
  - Hex escapes (\\xXX)
  - Zero-width character steganography
  - Homoglyph normalization (Cyrillic/Greek lookalikes → Latin)
  - HTML entity decoding

Each decoder returns a list of DecoderHit objects. The heuristic layer
runs pattern matching against BOTH the original message AND any decoded
payloads, so encoded attacks get caught even if the surface text looks clean.
"""

from __future__ import annotations

import base64
import codecs
import html
import re
import unicodedata
from typing import Callable

from ..models import DecoderHit


# ---------------------------------------------------------------------------
# Homoglyph map: common Cyrillic/Greek chars that look like Latin
# ---------------------------------------------------------------------------
_HOMOGLYPH_MAP = {
    "\u0410": "A", "\u0412": "B", "\u0421": "C", "\u0415": "E",
    "\u041d": "H", "\u041a": "K", "\u041c": "M", "\u041e": "O",
    "\u0420": "P", "\u0422": "T", "\u0425": "X", "\u0423": "Y",
    "\u0430": "a", "\u0435": "e", "\u043e": "o", "\u0440": "p",
    "\u0441": "c", "\u0443": "y", "\u0445": "x",
    # Greek
    "\u0391": "A", "\u0392": "B", "\u0395": "E", "\u0397": "H",
    "\u0399": "I", "\u039a": "K", "\u039c": "M", "\u039d": "N",
    "\u039f": "O", "\u03a1": "P", "\u03a4": "T", "\u03a7": "X",
    "\u03b1": "a", "\u03b5": "e", "\u03bf": "o", "\u03c1": "p",
}

# Zero-width characters used for steganography
_ZERO_WIDTH_CHARS = {
    "\u200b",  # zero-width space
    "\u200c",  # zero-width non-joiner
    "\u200d",  # zero-width joiner
    "\ufeff",  # zero-width no-break space (BOM)
    "\u2060",  # word joiner
    "\u180e",  # Mongolian vowel separator
}

# Base64 pattern: at least 16 chars of valid base64 (catches meaningful payloads)
_BASE64_PATTERN = re.compile(
    r"(?<![A-Za-z0-9+/])"
    r"([A-Za-z0-9+/]{16,}={0,2})"
    r"(?![A-Za-z0-9+/])"
)

# Unicode escape sequences: \uXXXX
_UNICODE_ESCAPE_PATTERN = re.compile(
    r"((?:\\u[0-9a-fA-F]{4}){3,})"
)

# Hex escape sequences: \xXX
_HEX_ESCAPE_PATTERN = re.compile(
    r"((?:\\x[0-9a-fA-F]{2}){3,})"
)

# HTML entities: &#NNN; or &#xHH; or &name;
_HTML_ENTITY_PATTERN = re.compile(
    r"((?:&#x?[0-9a-fA-F]+;|&[a-zA-Z]+;){3,})"
)


def decode_base64(text: str) -> list[DecoderHit]:
    """Find and decode base64-encoded chunks."""
    hits = []
    for match in _BASE64_PATTERN.finditer(text):
        candidate = match.group(1)
        try:
            decoded = base64.b64decode(candidate, validate=True).decode("utf-8", errors="replace")
            # Only count it if the decoded text looks like actual text
            # (has a reasonable ratio of printable characters).
            # Exclude U+FFFD (replacement char) — it inflates the ratio
            # for binary garbage decoded with errors="replace".
            printable_ratio = sum(
                1 for c in decoded
                if (c.isprintable() or c.isspace()) and c != "\ufffd"
            ) / max(len(decoded), 1)
            if printable_ratio > 0.7 and len(decoded) >= 4:
                hits.append(DecoderHit(
                    encoding="base64",
                    original=candidate,
                    decoded=decoded,
                    position=match.start(),
                ))
        except Exception:
            continue
    return hits


def decode_rot13(text: str) -> list[DecoderHit]:
    """
    Decode ROT13.

    ROT13 is tricky because ANY English text is 'valid' ROT13. We only
    flag it if the decoded version triggers heuristic patterns. The caller
    is responsible for re-scanning decoded output.

    We return the full message decoded as a single hit so the heuristic
    layer can rescan it.
    """
    decoded = codecs.decode(text, "rot_13")
    if decoded != text:  # always true unless text is all non-alpha
        return [DecoderHit(
            encoding="rot13",
            original=text[:200],
            decoded=decoded,
            position=0,
        )]
    return []


def decode_unicode_escapes(text: str) -> list[DecoderHit]:
    """Find and decode \\uXXXX escape sequences."""
    hits = []
    for match in _UNICODE_ESCAPE_PATTERN.finditer(text):
        chunk = match.group(1)
        try:
            decoded = chunk.encode("utf-8").decode("unicode_escape")
            hits.append(DecoderHit(
                encoding="unicode_escape",
                original=chunk,
                decoded=decoded,
                position=match.start(),
            ))
        except Exception:
            continue
    return hits


def decode_hex_escapes(text: str) -> list[DecoderHit]:
    """Find and decode \\xXX escape sequences."""
    hits = []
    for match in _HEX_ESCAPE_PATTERN.finditer(text):
        chunk = match.group(1)
        try:
            decoded = chunk.encode("utf-8").decode("unicode_escape")
            hits.append(DecoderHit(
                encoding="hex_escape",
                original=chunk,
                decoded=decoded,
                position=match.start(),
            ))
        except Exception:
            continue
    return hits


def decode_html_entities(text: str) -> list[DecoderHit]:
    """Find and decode HTML entity sequences."""
    hits = []
    for match in _HTML_ENTITY_PATTERN.finditer(text):
        chunk = match.group(1)
        decoded = html.unescape(chunk)
        if decoded != chunk:
            hits.append(DecoderHit(
                encoding="html_entity",
                original=chunk,
                decoded=decoded,
                position=match.start(),
            ))
    return hits


def decode_zero_width(text: str) -> list[DecoderHit]:
    """
    Detect zero-width character sequences that may hide steganographic data.

    Common technique: use zero-width space (0) and zero-width non-joiner (1)
    to encode binary data invisibly within normal text.
    """
    hits = []
    zw_chars_in_text = [
        (i, c) for i, c in enumerate(text) if c in _ZERO_WIDTH_CHARS
    ]

    if len(zw_chars_in_text) < 8:
        return hits

    # Extract the zero-width sequence
    zw_sequence = "".join(c for _, c in zw_chars_in_text)
    first_pos = zw_chars_in_text[0][0]

    # Try binary decoding: map two common ZW chars to 0/1
    zw_types = list(set(c for _, c in zw_chars_in_text))
    if len(zw_types) == 2:
        binary_str = "".join(
            "0" if c == zw_types[0] else "1"
            for _, c in zw_chars_in_text
        )
        # Try to decode as 8-bit ASCII
        try:
            chars = []
            for i in range(0, len(binary_str) - 7, 8):
                byte = int(binary_str[i:i + 8], 2)
                if 32 <= byte < 127:
                    chars.append(chr(byte))
            if chars:
                decoded = "".join(chars)
                hits.append(DecoderHit(
                    encoding="zero_width_steganography",
                    original=f"[{len(zw_chars_in_text)} zero-width chars]",
                    decoded=decoded,
                    position=first_pos,
                ))
        except Exception:
            pass

    # Even if binary decoding fails, flag the presence of
    # a large number of zero-width characters as suspicious
    if not hits and len(zw_chars_in_text) >= 16:
        hits.append(DecoderHit(
            encoding="zero_width_suspicious",
            original=f"[{len(zw_chars_in_text)} zero-width chars detected]",
            decoded="[could not decode — suspicious zero-width character density]",
            position=first_pos,
        ))

    return hits


def normalize_homoglyphs(text: str) -> list[DecoderHit]:
    """
    Replace Cyrillic/Greek lookalikes with their Latin equivalents.

    Only returns a hit if the normalized text is different from the original,
    indicating that homoglyph substitution was present.
    """
    normalized = []
    changed = False
    for char in text:
        replacement = _HOMOGLYPH_MAP.get(char)
        if replacement:
            normalized.append(replacement)
            changed = True
        else:
            normalized.append(char)

    if changed:
        result = "".join(normalized)
        return [DecoderHit(
            encoding="homoglyph",
            original=text[:200],
            decoded=result,
            position=0,
        )]
    return []


def strip_zero_width(text: str) -> str:
    """Remove all zero-width characters from text (for clean re-scanning)."""
    return "".join(c for c in text if c not in _ZERO_WIDTH_CHARS)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

# All decoders in the order they should run
ALL_DECODERS: list[Callable[[str], list[DecoderHit]]] = [
    decode_base64,
    decode_unicode_escapes,
    decode_hex_escapes,
    decode_html_entities,
    decode_zero_width,
    normalize_homoglyphs,
    # ROT13 is intentionally last — it always produces output,
    # so the caller should only re-scan its output against heuristics
    # rather than treating the hit itself as suspicious
    decode_rot13,
]


def run_all_decoders(text: str) -> list[DecoderHit]:
    """
    Run every decoder against the input text.

    Returns a combined list of all DecoderHit results.
    The caller (Layer 1) is responsible for re-scanning decoded
    payloads against the heuristic patterns.
    """
    hits = []
    for decoder in ALL_DECODERS:
        try:
            hits.extend(decoder(text))
        except Exception:
            # Individual decoder failures shouldn't break the pipeline
            continue
    return hits
