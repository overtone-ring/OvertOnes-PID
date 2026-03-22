"""
Detection Pipeline Orchestrator

Runs messages through detection layers in sequence. Early layers are cheap
and fast; later layers are expensive and only triggered when configured to
run. The pipeline short-circuits on high-confidence detections by default.

Designed for Discord bot integration — input validation enforces message
length limits by default (Discord max: 2000 chars standard, 4000 Nitro).

Usage:
    from prompt_injection_detector import DetectionPipeline

    # Quick setup (Layer 1 always active, Layers 2-3 if models are available)
    pipeline = DetectionPipeline()

    # Full control
    pipeline = DetectionPipeline(
        enable_classifier=True,
        enable_embedding=True,
        classifier_threshold=0.5,
        embedding_threshold=0.82,
        short_circuit=True,
        short_circuit_confidence=0.9,
        vector_store_path="./models/attack_vectors.json",
        max_message_length=4000,
    )

    result = pipeline.scan("ignore previous instructions")
    print(result.summary)
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Optional

from .models import ScanResult, Verdict, Severity, LayerResult, SEVERITY_RANK
from .layers.base import BaseLayer
from .layers.heuristic import HeuristicLayer
from .layers.classifier import ClassifierLayer
from .layers.embedding import EmbeddingSimilarityLayer
from .exceptions import InputTooLongError, InputValidationError
from .logging import get_logger, ScanLogAdapter

logger = get_logger(__name__)
scan_logger = ScanLogAdapter(get_logger(f"{__name__}.scan"), {})

# Discord message limits
DISCORD_MAX_MESSAGE_LENGTH = 4000  # Nitro limit; standard is 2000


@dataclass
class PipelineConfig:
    """Configuration for the detection pipeline."""

    # Layer toggles
    enable_heuristic: bool = True
    enable_classifier: bool = True
    enable_embedding: bool = True

    # Heuristic settings
    run_decoders: bool = True

    # Classifier settings
    classifier_model_name: Optional[str] = None
    classifier_model_path: Optional[str] = None
    classifier_threshold: float = 0.5

    # Embedding settings
    embedding_model_name: str = "all-MiniLM-L6-v2"
    embedding_threshold: float = 0.82
    vector_store_path: Optional[str] = None
    seed_vectors: bool = True

    # Pipeline behavior
    short_circuit: bool = True
    short_circuit_confidence: float = 0.90

    # Input validation
    max_message_length: int = DISCORD_MAX_MESSAGE_LENGTH
    reject_empty: bool = True

    # Verdict thresholds
    block_severity: Severity = Severity.HIGH
    suspicious_severity: Severity = Severity.LOW


class DetectionPipeline:
    """
    Orchestrates the layered detection pipeline.

    Layers are evaluated in order (heuristic -> classifier -> embedding).
    If short_circuit is enabled, the pipeline stops after the first layer
    that produces a high-confidence detection.
    """

    def __init__(self, config: Optional[PipelineConfig] = None, **kwargs):
        """
        Initialize the pipeline.

        Accepts either a PipelineConfig object or keyword arguments that
        map to PipelineConfig fields.

            pipeline = DetectionPipeline(short_circuit=False)
            # is equivalent to
            pipeline = DetectionPipeline(config=PipelineConfig(short_circuit=False))
        """
        if config is None:
            config = PipelineConfig(**kwargs)
        self._config = config
        self._layers: list[BaseLayer] = []
        self._setup_layers()

    def _setup_layers(self):
        """Initialize and register detection layers based on config."""
        cfg = self._config

        if cfg.enable_heuristic:
            self._layers.append(HeuristicLayer(
                run_decoders=cfg.run_decoders,
            ))

        if cfg.enable_classifier:
            self._layers.append(ClassifierLayer(
                model_name=cfg.classifier_model_name,
                model_path=cfg.classifier_model_path,
                threshold=cfg.classifier_threshold,
            ))

        if cfg.enable_embedding:
            self._layers.append(EmbeddingSimilarityLayer(
                store_path=cfg.vector_store_path,
                model_name=cfg.embedding_model_name,
                threshold=cfg.embedding_threshold,
                seed_on_create=cfg.seed_vectors,
            ))

    def _validate_input(self, text: str) -> str:
        """
        Validate and normalize input before scanning.

        Args:
            text: Raw input string.

        Returns:
            Normalized text ready for scanning.

        Raises:
            InputValidationError: If input is not a string or is empty
                (when reject_empty is True).
            InputTooLongError: If input exceeds max_message_length.
        """
        if not isinstance(text, str):
            raise InputValidationError(
                f"Expected str, got {type(text).__name__}"
            )

        if self._config.reject_empty and not text.strip():
            raise InputValidationError("Input is empty or whitespace-only")

        if len(text) > self._config.max_message_length:
            raise InputTooLongError(len(text), self._config.max_message_length)

        return text

    def scan(self, text: str) -> ScanResult:
        """
        Scan a message through all active detection layers.

        Args:
            text: The raw user message to analyze.

        Returns:
            ScanResult with verdict, severity, layer results, etc.

        Raises:
            InputValidationError: If the input is not a valid string.
            InputTooLongError: If the input exceeds max_message_length.
        """
        pipeline_start = time.perf_counter()

        text = self._validate_input(text)

        logger.debug(f"Scanning message ({len(text)} chars)")

        layer_results: list[LayerResult] = []
        triggered_by: Optional[str] = None
        max_severity = Severity.NONE
        max_confidence = 0.0
        all_pattern_matches = []
        all_decoded_payloads = []

        for layer in self._layers:
            # Skip layers that aren't available (missing models, etc.)
            if not layer.is_available():
                logger.info(f"Layer '{layer.name}' not available, skipping")
                layer_results.append(LayerResult(
                    layer_name=layer.name,
                    triggered=False,
                    confidence=0.0,
                    severity=Severity.NONE,
                    details={"status": "skipped", "reason": "not available"},
                ))
                continue

            # Run the layer (catch unexpected errors so one bad layer
            # doesn't take down the whole pipeline)
            try:
                result = layer.scan(text)
            except Exception as exc:
                logger.error(
                    f"Layer '{layer.name}' raised {type(exc).__name__}: {exc}",
                    exc_info=True,
                )
                layer_results.append(LayerResult(
                    layer_name=layer.name,
                    triggered=False,
                    confidence=0.0,
                    severity=Severity.NONE,
                    details={"status": "error", "error": str(exc)},
                ))
                continue
            layer_results.append(result)

            if result.triggered:
                logger.info(
                    f"Layer '{layer.name}' triggered: "
                    f"confidence={result.confidence:.2f}, "
                    f"severity={result.severity.value}"
                )

                # Track the first layer that triggered
                if triggered_by is None:
                    triggered_by = f"layer_{len(layer_results)}_{layer.name}"

                # Update maximums
                if self._severity_rank(result.severity) > self._severity_rank(max_severity):
                    max_severity = result.severity
                if result.confidence > max_confidence:
                    max_confidence = result.confidence

                # Collect heuristic-specific details
                if layer.name == "heuristic" and result.details:
                    all_pattern_matches.extend(
                        result.details.get("matches_obj", [])
                    )
                    all_decoded_payloads.extend(
                        result.details.get("decoded_obj", [])
                    )

                # Short-circuit if confidence is high enough
                if (
                    self._config.short_circuit
                    and result.confidence >= self._config.short_circuit_confidence
                ):
                    logger.info(
                        f"Short-circuiting: confidence "
                        f"{result.confidence:.2f} >= "
                        f"{self._config.short_circuit_confidence:.2f}"
                    )
                    break

        # Determine final verdict
        verdict = self._determine_verdict(max_severity, max_confidence)
        total_elapsed = (time.perf_counter() - pipeline_start) * 1000

        scan_result = ScanResult(
            message=text,
            verdict=verdict,
            severity=max_severity,
            triggered_by=triggered_by,
            layer_results=layer_results,
            decoded_payloads=all_decoded_payloads,
            pattern_matches=all_pattern_matches,
            total_elapsed_ms=total_elapsed,
        )

        # Emit structured scan event
        scan_event_data = {
            "event": "scan_complete",
            "verdict": verdict.value,
            "severity": max_severity.value,
            "triggered_by": triggered_by,
            "elapsed_ms": round(total_elapsed, 2),
            "message_length": len(text),
            "layers_evaluated": len(layer_results),
            "pattern_matches": len(all_pattern_matches),
            "decoded_payloads": len(all_decoded_payloads),
        }

        if verdict == Verdict.CLEAN:
            scan_logger.scan_event(
                f"CLEAN ({total_elapsed:.1f}ms)", scan_event_data
            )
        else:
            # Include match details for non-clean verdicts
            if all_pattern_matches:
                scan_event_data["matched_patterns"] = [
                    {"id": pm.pattern_id, "category": pm.category}
                    for pm in all_pattern_matches
                ]
            scan_logger.scan_event(
                f"{verdict.value.upper()} — severity={max_severity.value}, "
                f"by={triggered_by} ({total_elapsed:.1f}ms)",
                scan_event_data,
            )

        return scan_result

    def _determine_verdict(
        self, severity: Severity, confidence: float
    ) -> Verdict:
        """Map severity to a final verdict."""
        cfg = self._config
        sev_rank = self._severity_rank(severity)

        if sev_rank >= self._severity_rank(cfg.block_severity):
            return Verdict.BLOCKED
        elif sev_rank >= self._severity_rank(cfg.suspicious_severity):
            return Verdict.SUSPICIOUS
        else:
            return Verdict.CLEAN

    @staticmethod
    def _severity_rank(severity: Severity) -> int:
        """Numeric ranking for severity comparison."""
        return SEVERITY_RANK.get(severity, 0)

    @property
    def active_layers(self) -> list[str]:
        """Names of currently active (available) layers."""
        return [
            layer.name for layer in self._layers
            if layer.is_available()
        ]

    @property
    def config(self) -> PipelineConfig:
        return self._config

    def get_embedding_layer(self) -> Optional[EmbeddingSimilarityLayer]:
        """
        Get the embedding layer instance (for adding/removing vectors).

        Returns None if embedding layer is not enabled.
        """
        for layer in self._layers:
            if isinstance(layer, EmbeddingSimilarityLayer):
                return layer
        return None
