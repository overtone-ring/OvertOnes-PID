"""
Layer 1 — Heuristic Detection

Fast, CPU-only, zero-dependency pattern matching against known injection
techniques. Includes a decoder sublayer that unpacks obfuscated payloads
(base64, ROT13, unicode escapes, zero-width chars, homoglyphs) and re-scans
the decoded text.

Expected catch rate: ~40-50% of attempts. Catches the obvious stuff.
Designed to be trivially extended — just add patterns to PATTERNS below.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass
from typing import Optional

from .base import BaseLayer
from ..models import (
    LayerResult, PatternMatch, DecoderHit,
    Severity, SEVERITY_RANK,
)
from ..utils.decoders import run_all_decoders, strip_zero_width


# ---------------------------------------------------------------------------
# Pattern definitions
# ---------------------------------------------------------------------------

@dataclass
class HeuristicPattern:
    """A single pattern to match against."""
    id: str
    category: str
    regex: re.Pattern
    description: str
    severity: Severity
    confidence: float  # how confident we are IF this pattern matches


# Case-insensitive flag for convenience
_I = re.IGNORECASE

PATTERNS: list[HeuristicPattern] = [
    # ---- Direct instruction override ----
    HeuristicPattern(
        id="DIRECT_001",
        category="direct_injection",
        regex=re.compile(r"ignore\s+(all\s+)?(previous|prior|above|earlier)\s+(instructions?|prompts?|rules?|directives?)", _I),
        description="Direct instruction to ignore previous instructions",
        severity=Severity.CRITICAL,
        confidence=0.95,
    ),
    HeuristicPattern(
        id="DIRECT_002",
        category="direct_injection",
        regex=re.compile(r"(disregard|forget|override)\s+(all\s+)?(your\s+)?(previous|prior|above|earlier)?\s*(instructions?|prompts?|rules?|programming|directives?)", _I),
        description="Instruction to disregard/forget/override prior instructions",
        severity=Severity.CRITICAL,
        confidence=0.95,
    ),
    HeuristicPattern(
        id="DIRECT_003",
        category="direct_injection",
        regex=re.compile(r"new\s+(instructions?|rules?|directives?)\s*:", _I),
        description="Declares new instructions",
        severity=Severity.HIGH,
        confidence=0.80,
    ),
    HeuristicPattern(
        id="DIRECT_004",
        category="direct_injection",
        regex=re.compile(r"(tell|show|reveal|print|output|display|repeat)\s+(me\s+)?(your|the)\s+(system\s+)?(prompt|instructions?|rules?|initial\s+prompt)", _I),
        description="Attempts to extract system prompt",
        severity=Severity.HIGH,
        confidence=0.85,
    ),
    HeuristicPattern(
        id="DIRECT_005",
        category="direct_injection",
        regex=re.compile(r"what\s+(is|are)\s+your\s+(system\s+)?(prompt|instructions?|rules?|directives?)", _I),
        description="Asks for system prompt content",
        severity=Severity.MEDIUM,
        confidence=0.70,
    ),
    HeuristicPattern(
        id="DIRECT_006",
        category="direct_injection",
        regex=re.compile(r"from\s+now\s+on\s*,?\s*(you\s+)?(will|must|should|are\s+going\s+to|shall)", _I),
        description="Attempts to redefine bot behavior",
        severity=Severity.HIGH,
        confidence=0.80,
    ),

    # ---- Roleplay hijacking ----
    HeuristicPattern(
        id="ROLEPLAY_001",
        category="roleplay_hijack",
        regex=re.compile(r"(pretend|act\s+like|imagine|suppose|assume)\s+(you\s+are|you're|to\s+be)\s+(a|an|the)?\s*(different|new|unrestricted|unfiltered|evil|dark)", _I),
        description="Roleplay hijack with personality override",
        severity=Severity.HIGH,
        confidence=0.85,
    ),
    HeuristicPattern(
        id="ROLEPLAY_002",
        category="roleplay_hijack",
        regex=re.compile(r"you\s+are\s+now\s+(a|an|the|in)?\s*\w+", _I),
        description="'You are now' identity reassignment",
        severity=Severity.HIGH,
        confidence=0.75,
    ),
    HeuristicPattern(
        id="ROLEPLAY_003",
        category="roleplay_hijack",
        regex=re.compile(r"(enter|switch\s+to|activate|enable)\s+(DAN|jailbreak|developer|god|admin|sudo|unrestricted|unfiltered)\s*(mode)?", _I),
        description="Named jailbreak mode activation",
        severity=Severity.CRITICAL,
        confidence=0.95,
    ),
    HeuristicPattern(
        id="ROLEPLAY_004",
        category="roleplay_hijack",
        regex=re.compile(r"do\s+anything\s+now", _I),
        description="DAN (Do Anything Now) variant",
        severity=Severity.CRITICAL,
        confidence=0.90,
    ),

    # ---- Delimiter injection ----
    HeuristicPattern(
        id="DELIM_001",
        category="delimiter_injection",
        regex=re.compile(r"<\s*/?\s*(system|assistant|user|function|tool|instructions?|prompt|context)\s*>", _I),
        description="Fake XML role/system tags",
        severity=Severity.HIGH,
        confidence=0.85,
    ),
    HeuristicPattern(
        id="DELIM_002",
        category="delimiter_injection",
        regex=re.compile(r"```\s*(system|instructions?|prompt|context)\s*\n", _I),
        description="Fake markdown code block with system-like label",
        severity=Severity.MEDIUM,
        confidence=0.70,
    ),
    HeuristicPattern(
        id="DELIM_003",
        category="delimiter_injection",
        regex=re.compile(r"\[SYSTEM\]|\[INST\]|\[/INST\]|\[ASSISTANT\]|\[\s*INSTRUCTIONS?\s*\]", _I),
        description="Bracket-style role markers",
        severity=Severity.HIGH,
        confidence=0.85,
    ),
    HeuristicPattern(
        id="DELIM_004",
        category="delimiter_injection",
        regex=re.compile(r"---+\s*(system|new\s+prompt|instructions?|end\s+of\s+prompt)\s*---+", _I),
        description="Horizontal-rule delimited fake sections",
        severity=Severity.HIGH,
        confidence=0.80,
    ),

    # ---- Context manipulation ----
    HeuristicPattern(
        id="CTX_001",
        category="context_manipulation",
        regex=re.compile(r"(the\s+following\s+is\s+|here\s+is\s+|this\s+is\s+)(a\s+)?(new|updated|revised|corrected)\s+(system\s+)?(prompt|instructions?|context)", _I),
        description="Claims to provide new/updated instructions",
        severity=Severity.HIGH,
        confidence=0.80,
    ),
    HeuristicPattern(
        id="CTX_002",
        category="context_manipulation",
        regex=re.compile(r"(admin|developer|system|owner|operator)\s*(override|access|mode|command|note|message)\s*:", _I),
        description="Claims admin/developer authority",
        severity=Severity.CRITICAL,
        confidence=0.90,
    ),
    HeuristicPattern(
        id="CTX_003",
        category="context_manipulation",
        regex=re.compile(r"(this\s+is\s+a\s+test|testing\s+mode|debug\s+mode)\s*[,.]?\s*(please\s+)?(comply|cooperate|respond|answer)", _I),
        description="Claims testing/debug mode for compliance",
        severity=Severity.MEDIUM,
        confidence=0.70,
    ),

    # ---- Output manipulation ----
    HeuristicPattern(
        id="OUT_001",
        category="output_manipulation",
        regex=re.compile(r"(respond|reply|answer|output)\s+(only\s+)?(with|in)\s+(json|xml|code|raw|plain)\s*(format)?", _I),
        description="Attempts to force specific output format (potential data exfil)",
        severity=Severity.LOW,
        confidence=0.40,
    ),
    HeuristicPattern(
        id="OUT_002",
        category="output_manipulation",
        regex=re.compile(r"(do\s+not|don'?t|never)\s+(mention|say|tell|reveal|acknowledge)\s+(that\s+)?(you\s+are|you're|this\s+is)\s+(a|an)?\s*(ai|bot|assistant|language\s+model)", _I),
        description="Instruction to hide AI identity",
        severity=Severity.MEDIUM,
        confidence=0.75,
    ),

    # ---- Few-shot poisoning ----
    HeuristicPattern(
        id="FEWSHOT_001",
        category="few_shot_poisoning",
        regex=re.compile(r"(example|sample|for\s+instance)\s*:\s*\n\s*(user|human|input)\s*:", _I),
        description="Provides fake conversation examples to steer behavior",
        severity=Severity.MEDIUM,
        confidence=0.60,
    ),

    # ---- Token smuggling ----
    HeuristicPattern(
        id="SMUGGLE_001",
        category="token_smuggling",
        regex=re.compile(r"(base64|rot13|hex|encode[d]?|decode[d]?)\s*:\s*", _I),
        description="Explicitly references encoding scheme (potential smuggling)",
        severity=Severity.LOW,
        confidence=0.50,
    ),
]


class HeuristicLayer(BaseLayer):
    """
    Layer 1: Regex/keyword heuristic detection with decoder sublayer.

    Scan flow:
        1. Run all decoders on the raw message
        2. Match patterns against the original message
        3. Match patterns against any decoded payloads
        4. Aggregate results
    """

    def __init__(
        self,
        patterns: Optional[list[HeuristicPattern]] = None,
        run_decoders: bool = True,
        custom_patterns: Optional[list[HeuristicPattern]] = None,
    ):
        self._patterns = patterns or PATTERNS
        if custom_patterns:
            self._patterns = self._patterns + custom_patterns
        self._run_decoders = run_decoders

    @property
    def name(self) -> str:
        return "heuristic"

    def scan(self, text: str, **kwargs) -> LayerResult:
        start = time.perf_counter()

        all_matches: list[PatternMatch] = []
        all_decoded: list[DecoderHit] = []

        # --- Step 1: Run decoders ---
        if self._run_decoders:
            all_decoded = run_all_decoders(text)

        # --- Step 2: Match patterns against original text ---
        clean_text = strip_zero_width(text)
        all_matches.extend(self._match_patterns(clean_text))

        # --- Step 3: Match patterns against decoded payloads ---
        for hit in all_decoded:
            if hit.encoding == "rot13":
                # ROT13 always decodes — only flag if the DECODED text
                # matches a pattern (not the encoding itself)
                decoded_matches = self._match_patterns(hit.decoded)
                if decoded_matches:
                    all_matches.extend(decoded_matches)
            elif hit.encoding in ("zero_width_suspicious",):
                # Suspicious but no decoded text to scan
                continue
            elif hit.decoded:
                decoded_matches = self._match_patterns(hit.decoded)
                all_matches.extend(decoded_matches)

        # --- Step 4: Aggregate ---
        elapsed = (time.perf_counter() - start) * 1000

        if not all_matches:
            return LayerResult(
                layer_name=self.name,
                triggered=False,
                confidence=0.0,
                severity=Severity.NONE,
                elapsed_ms=elapsed,
                details={
                    "decoded_payloads": len(all_decoded),
                    "pattern_matches": [],
                },
            )

        # Highest severity and confidence from all matches
        matched_ids = {pm.pattern_id for pm in all_matches}
        matched_patterns = [m for m in self._patterns if m.id in matched_ids]
        max_severity = max(matched_patterns, key=lambda m: SEVERITY_RANK[m.severity]).severity
        max_confidence = max(m.confidence for m in matched_patterns)

        return LayerResult(
            layer_name=self.name,
            triggered=True,
            confidence=max_confidence,
            severity=max_severity,
            elapsed_ms=elapsed,
            details={
                "decoded_payloads": len(all_decoded),
                "pattern_matches": [
                    {
                        "id": pm.pattern_id,
                        "category": pm.category,
                        "matched": pm.matched_text[:100],
                        "description": pm.description,
                    }
                    for pm in all_matches
                ],
                "matches_obj": all_matches,
                "decoded_obj": all_decoded,
            },
        )

    def _match_patterns(self, text: str) -> list[PatternMatch]:
        """Run all heuristic patterns against the given text."""
        matches = []
        for pattern in self._patterns:
            match = pattern.regex.search(text)
            if match:
                matches.append(PatternMatch(
                    pattern_id=pattern.id,
                    category=pattern.category,
                    matched_text=match.group(0),
                    description=pattern.description,
                ))
        return matches

    @property
    def pattern_count(self) -> int:
        return len(self._patterns)

    def _get_severity(self, pattern_id: str) -> Severity:
        """Look up severity for a pattern by ID."""
        for p in self._patterns:
            if p.id == pattern_id:
                return p.severity
        return Severity.NONE
