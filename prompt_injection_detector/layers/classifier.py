"""
Layer 2 — Small Classifier Model

Wraps a local transformer-based classifier that scores messages for
prompt injection probability. No API calls, runs on CPU.

Supported models (in order of preference):
    1. Meta Prompt Guard 2 (86M params, mDeBERTa, 97.5% recall @ 1% FPR)
       - HuggingFace: meta-llama/Prompt-Guard-86M
    2. ProtectAI DeBERTa-v3-base (~200M params, Apache 2.0, ~95% accuracy)
       - HuggingFace: protectai/deberta-v3-base-prompt-injection-v2

The layer auto-detects which model is available. If neither is installed,
it reports itself as unavailable and the pipeline skips it.

Model download is NOT automatic — the user must download the model
themselves. This is intentional: no surprise multi-GB downloads.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Optional

from .base import BaseLayer
from ..models import LayerResult, Severity
from ..exceptions import ModelNotAvailableError, ModelLoadError

from ..logging import get_logger

logger = get_logger(__name__)


# Model configurations
SUPPORTED_MODELS = {
    "prompt-guard-86m": {
        "hf_id": "meta-llama/Prompt-Guard-86M",
        "label_map": {0: "benign", 1: "injection", 2: "jailbreak"},
        "injection_labels": {1, 2},
    },
    "protectai-deberta-v3": {
        "hf_id": "protectai/deberta-v3-base-prompt-injection-v2",
        "label_map": {0: "safe", 1: "injection"},
        "injection_labels": {1},
    },
}


class ClassifierLayer(BaseLayer):
    """
    Layer 2: Local ML classifier for prompt injection detection.

    Usage:
        # Auto-detect available model
        layer = ClassifierLayer()

        # Or specify a model
        layer = ClassifierLayer(model_name="prompt-guard-86m")

        # Or point to a local directory
        layer = ClassifierLayer(model_path="/path/to/model")
    """

    def __init__(
        self,
        model_name: Optional[str] = None,
        model_path: Optional[str] = None,
        threshold: float = 0.5,
        device: str = "cpu",
        max_length: int = 512,
    ):
        self._model_name = model_name
        self._model_path = model_path
        self._threshold = threshold
        self._device = device
        self._max_length = max_length

        self._model = None
        self._tokenizer = None
        self._config = None
        self._loaded = False
        self._load_error: Optional[str] = None

    @property
    def name(self) -> str:
        return "classifier"

    def _load_model(self) -> bool:
        """Attempt to load the classifier model. Returns True on success."""
        if self._loaded:
            return True

        try:
            from transformers import (
                AutoTokenizer,
                AutoModelForSequenceClassification,
            )
        except ImportError:
            self._load_error = (
                "transformers library not installed. "
                "Install with: pip install transformers torch"
            )
            logger.warning(self._load_error)
            return False

        # If a local path was provided, use it directly
        if self._model_path:
            return self._load_from_path(self._model_path)

        # If a model name was specified, try that one
        if self._model_name:
            if self._model_name in SUPPORTED_MODELS:
                self._config = SUPPORTED_MODELS[self._model_name]
                return self._load_from_hf(self._config["hf_id"])
            else:
                self._load_error = f"Unknown model: {self._model_name}"
                return False

        # Auto-detect: try each supported model
        for name, config in SUPPORTED_MODELS.items():
            try:
                if self._load_from_hf(config["hf_id"]):
                    self._model_name = name
                    self._config = config
                    logger.info(f"Auto-detected model: {name}")
                    return True
            except Exception:
                continue

        self._load_error = (
            "No supported classifier model found. Download one with:\n"
            "  pip install transformers torch\n"
            "  python -c \"from transformers import AutoModel; "
            "AutoModel.from_pretrained('meta-llama/Prompt-Guard-86M')\""
        )
        logger.warning(self._load_error)
        return False

    def _load_from_hf(self, model_id: str) -> bool:
        """Load a model from HuggingFace (cached or remote)."""
        from transformers import (
            AutoTokenizer,
            AutoModelForSequenceClassification,
        )

        try:
            self._tokenizer = AutoTokenizer.from_pretrained(
                model_id, local_files_only=True
            )
            self._model = AutoModelForSequenceClassification.from_pretrained(
                model_id, local_files_only=True
            )
            self._model.to(self._device)
            self._model.eval()
            self._loaded = True
            return True
        except OSError:
            # Model not cached locally
            return False

    def _load_from_path(self, path: str) -> bool:
        """Load a model from a local directory."""
        from transformers import (
            AutoTokenizer,
            AutoModelForSequenceClassification,
        )

        model_dir = Path(path)
        if not model_dir.exists():
            self._load_error = f"Model path does not exist: {path}"
            return False

        try:
            self._tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
            self._model = AutoModelForSequenceClassification.from_pretrained(
                str(model_dir)
            )
            self._model.to(self._device)
            self._model.eval()
            self._loaded = True

            # Try to infer config from model output shape
            # Default to binary classification if unknown
            if not self._config:
                num_labels = self._model.config.num_labels
                if num_labels == 3:
                    self._config = SUPPORTED_MODELS.get("prompt-guard-86m", {
                        "label_map": {i: f"label_{i}" for i in range(num_labels)},
                        "injection_labels": set(range(1, num_labels)),
                    })
                else:
                    self._config = {
                        "label_map": {i: f"label_{i}" for i in range(num_labels)},
                        "injection_labels": set(range(1, num_labels)),
                    }
            return True
        except Exception as e:
            self._load_error = f"Failed to load model from {path}: {e}"
            return False

    def is_available(self) -> bool:
        """Check if a classifier model is loaded or can be loaded."""
        if self._loaded:
            return True
        return self._load_model()

    def scan(self, text: str, **kwargs) -> LayerResult:
        start = time.perf_counter()

        if not self._load_model():
            elapsed = (time.perf_counter() - start) * 1000
            return LayerResult(
                layer_name=self.name,
                triggered=False,
                confidence=0.0,
                severity=Severity.NONE,
                elapsed_ms=elapsed,
                details={
                    "status": "unavailable",
                    "error": self._load_error,
                },
            )

        try:
            import torch

            inputs = self._tokenizer(
                text,
                return_tensors="pt",
                truncation=True,
                max_length=self._max_length,
                padding=True,
            ).to(self._device)

            with torch.no_grad():
                outputs = self._model(**inputs)
                probs = torch.softmax(outputs.logits, dim=-1)[0]

            # Get probability of injection
            injection_labels = self._config.get("injection_labels", {1})
            injection_prob = sum(
                probs[label].item() for label in injection_labels
            )

            # Get the predicted label
            predicted_idx = torch.argmax(probs).item()
            label_map = self._config.get("label_map", {})
            predicted_label = label_map.get(predicted_idx, f"label_{predicted_idx}")

            triggered = injection_prob >= self._threshold
            elapsed = (time.perf_counter() - start) * 1000

            # Map probability to severity
            if injection_prob >= 0.9:
                severity = Severity.CRITICAL
            elif injection_prob >= 0.75:
                severity = Severity.HIGH
            elif injection_prob >= 0.5:
                severity = Severity.MEDIUM
            elif injection_prob >= 0.3:
                severity = Severity.LOW
            else:
                severity = Severity.NONE

            return LayerResult(
                layer_name=self.name,
                triggered=triggered,
                confidence=injection_prob,
                severity=severity if triggered else Severity.NONE,
                elapsed_ms=elapsed,
                details={
                    "model": self._model_name or "custom",
                    "predicted_label": predicted_label,
                    "injection_probability": round(injection_prob, 4),
                    "all_probabilities": {
                        label_map.get(i, f"label_{i}"): round(probs[i].item(), 4)
                        for i in range(len(probs))
                    },
                    "threshold": self._threshold,
                },
            )

        except Exception as e:
            elapsed = (time.perf_counter() - start) * 1000
            logger.error(f"Classifier inference failed: {e}")
            return LayerResult(
                layer_name=self.name,
                triggered=False,
                confidence=0.0,
                severity=Severity.NONE,
                elapsed_ms=elapsed,
                details={"status": "error", "error": str(e)},
            )
