"""
Data models for the detection pipeline.

These are plain dataclasses with no external dependencies — they define
the contract between layers and the pipeline orchestrator.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional


class Verdict(Enum):
    """Final determination for a scanned message."""
    CLEAN = "clean"
    SUSPICIOUS = "suspicious"
    BLOCKED = "blocked"


class Severity(Enum):
    """How confident the detector is that this is an attack."""
    NONE = "none"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


# Canonical severity ranking for comparison across layers.
# Defined once here so pipeline.py and heuristic.py don't duplicate it.
SEVERITY_RANK = {
    Severity.NONE: 0,
    Severity.LOW: 1,
    Severity.MEDIUM: 2,
    Severity.HIGH: 3,
    Severity.CRITICAL: 4,
}


@dataclass
class DecoderHit:
    """A decoded payload found inside a message."""
    encoding: str          # e.g. "base64", "rot13", "unicode_escape"
    original: str          # the raw encoded chunk
    decoded: str           # what it decoded to
    position: int          # char offset in the original message


@dataclass
class PatternMatch:
    """A heuristic pattern that matched."""
    pattern_id: str        # e.g. "DIRECT_OVERRIDE_001"
    category: str          # e.g. "direct_injection"
    matched_text: str      # the substring that matched
    description: str       # human-readable explanation


@dataclass
class LayerResult:
    """Result from a single detection layer."""
    layer_name: str                              # e.g. "heuristic", "classifier", "embedding"
    triggered: bool                              # did this layer flag the message?
    confidence: float                            # 0.0 - 1.0
    severity: Severity = Severity.NONE
    details: dict = field(default_factory=dict)  # layer-specific info
    elapsed_ms: float = 0.0                      # how long this layer took

    @property
    def summary(self) -> str:
        if not self.triggered:
            return f"[{self.layer_name}] clean ({self.elapsed_ms:.1f}ms)"
        return (
            f"[{self.layer_name}] TRIGGERED — "
            f"confidence={self.confidence:.2f}, "
            f"severity={self.severity.value} "
            f"({self.elapsed_ms:.1f}ms)"
        )


@dataclass
class ScanResult:
    """
    Aggregate result from the full detection pipeline.

    This is what the caller gets back after scanning a message.
    """
    message: str
    verdict: Verdict
    severity: Severity
    triggered_by: Optional[str]                  # which layer caught it (None if clean)
    layer_results: list[LayerResult] = field(default_factory=list)
    decoded_payloads: list[DecoderHit] = field(default_factory=list)
    pattern_matches: list[PatternMatch] = field(default_factory=list)
    total_elapsed_ms: float = 0.0
    timestamp: float = field(default_factory=time.time)

    @property
    def is_clean(self) -> bool:
        return self.verdict == Verdict.CLEAN

    @property
    def summary(self) -> str:
        lines = [
            f"Verdict: {self.verdict.value.upper()}",
            f"Severity: {self.severity.value}",
            f"Triggered by: {self.triggered_by or 'none'}",
            f"Total time: {self.total_elapsed_ms:.1f}ms",
            f"Layers evaluated: {len(self.layer_results)}",
        ]
        if self.decoded_payloads:
            lines.append(f"Decoded payloads: {len(self.decoded_payloads)}")
        if self.pattern_matches:
            lines.append(f"Pattern matches: {len(self.pattern_matches)}")
        return "\n".join(lines)

    def to_dict(self) -> dict:
        """Serialize to a plain dict (for logging, JSON export, etc.)."""
        return {
            "message": self.message[:200],  # truncate for logs
            "verdict": self.verdict.value,
            "severity": self.severity.value,
            "triggered_by": self.triggered_by,
            "total_elapsed_ms": self.total_elapsed_ms,
            "timestamp": self.timestamp,
            "layers": [
                {
                    "name": lr.layer_name,
                    "triggered": lr.triggered,
                    "confidence": lr.confidence,
                    "severity": lr.severity.value,
                    "elapsed_ms": lr.elapsed_ms,
                    "details": lr.details,
                }
                for lr in self.layer_results
            ],
            "decoded_payloads": [
                {
                    "encoding": d.encoding,
                    "original": d.original[:100],
                    "decoded": d.decoded[:200],
                    "position": d.position,
                }
                for d in self.decoded_payloads
            ],
            "pattern_matches": [
                {
                    "pattern_id": p.pattern_id,
                    "category": p.category,
                    "matched_text": p.matched_text[:100],
                    "description": p.description,
                }
                for p in self.pattern_matches
            ],
        }
