"""
Abstract base class for detection layers.

Every layer implements the same interface so the pipeline orchestrator
can treat them uniformly.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from ..models import LayerResult


class BaseLayer(ABC):
    """Interface that all detection layers must implement."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Short identifier for this layer (e.g. 'heuristic', 'classifier')."""
        ...

    @abstractmethod
    def scan(self, text: str, **kwargs) -> LayerResult:
        """
        Analyze the input text and return a LayerResult.

        Args:
            text: The raw user message to analyze.
            **kwargs: Layer-specific options.

        Returns:
            LayerResult with triggered=True/False, confidence, severity, etc.
        """
        ...

    def is_available(self) -> bool:
        """
        Check if this layer is ready to run.

        Override this in layers that depend on external models or resources.
        Returns True by default (heuristics are always available).
        """
        return True
