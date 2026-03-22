#!/usr/bin/env python3
"""
Download detection models for the prompt injection detector.

Usage:
    python scripts/download_models.py                # download all models
    python scripts/download_models.py --classifier   # classifier model only
    python scripts/download_models.py --embedding    # embedding model only
    python scripts/download_models.py --list         # show available models

Models are cached by HuggingFace's default cache (~/.cache/huggingface/).
Total download size: ~350MB (classifier ~330MB + embedding ~80MB).
"""

import argparse
import sys
import os


# Model registry — single source of truth
MODELS = {
    "classifier": {
        "prompt-guard-86m": {
            "hf_id": "meta-llama/Prompt-Guard-86M",
            "description": "Meta Prompt Guard 2 (86M params, mDeBERTa, multilingual)",
            "size": "~330MB",
            "license": "Meta Llama 3 Community License",
            "requires_auth": True,
        },
        "protectai-deberta-v3": {
            "hf_id": "protectai/deberta-v3-base-prompt-injection-v2",
            "description": "ProtectAI DeBERTa-v3-base (200M params, English only)",
            "size": "~800MB",
            "license": "Apache 2.0",
            "requires_auth": False,
        },
    },
    "embedding": {
        "all-MiniLM-L6-v2": {
            "hf_id": "sentence-transformers/all-MiniLM-L6-v2",
            "description": "Sentence-BERT MiniLM (80MB, English, general purpose)",
            "size": "~80MB",
            "license": "Apache 2.0",
            "requires_auth": False,
        },
    },
}

DEFAULT_CLASSIFIER = "protectai-deberta-v3"
DEFAULT_EMBEDDING = "all-MiniLM-L6-v2"


def check_dependencies():
    """Verify required packages are installed."""
    missing = []

    try:
        import transformers  # noqa: F401
    except ImportError:
        missing.append("transformers")

    try:
        import torch  # noqa: F401
    except ImportError:
        missing.append("torch")

    try:
        import sentence_transformers  # noqa: F401
    except ImportError:
        missing.append("sentence-transformers")

    if missing:
        print(f"Missing dependencies: {', '.join(missing)}")
        print(f"Install with: pip install {' '.join(missing)}")
        print("Or install all extras: pip install '.[all]'")
        return False
    return True


def download_classifier(model_key: str = DEFAULT_CLASSIFIER):
    """Download a classifier model from HuggingFace."""
    if model_key not in MODELS["classifier"]:
        print(f"Unknown classifier model: {model_key}")
        print(f"Available: {', '.join(MODELS['classifier'].keys())}")
        return False

    model_info = MODELS["classifier"][model_key]
    hf_id = model_info["hf_id"]

    print(f"\n--- Downloading classifier: {model_key} ---")
    print(f"  HuggingFace ID: {hf_id}")
    print(f"  Size: {model_info['size']}")
    print(f"  License: {model_info['license']}")

    if model_info.get("requires_auth"):
        token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
        if not token:
            print(
                f"\n  NOTE: {hf_id} requires HuggingFace authentication."
                f"\n  1. Create a token at https://huggingface.co/settings/tokens"
                f"\n  2. Accept the model license at https://huggingface.co/{hf_id}"
                f"\n  3. Run: export HF_TOKEN=your_token_here"
                f"\n  4. Then re-run this script."
                f"\n"
                f"\n  Alternatively, use --classifier protectai-deberta-v3 (no auth required)."
            )
            return False

    try:
        from transformers import AutoTokenizer, AutoModelForSequenceClassification

        print(f"  Downloading tokenizer...")
        AutoTokenizer.from_pretrained(hf_id)
        print(f"  Downloading model weights...")
        AutoModelForSequenceClassification.from_pretrained(hf_id)
        print(f"  Done! Model cached locally.")
        return True

    except Exception as e:
        print(f"  Failed: {e}")
        return False


def download_embedding(model_key: str = DEFAULT_EMBEDDING):
    """Download an embedding model."""
    if model_key not in MODELS["embedding"]:
        print(f"Unknown embedding model: {model_key}")
        print(f"Available: {', '.join(MODELS['embedding'].keys())}")
        return False

    model_info = MODELS["embedding"][model_key]
    hf_id = model_info["hf_id"]

    print(f"\n--- Downloading embedding model: {model_key} ---")
    print(f"  HuggingFace ID: {hf_id}")
    print(f"  Size: {model_info['size']}")
    print(f"  License: {model_info['license']}")

    try:
        from sentence_transformers import SentenceTransformer

        print(f"  Downloading...")
        SentenceTransformer(hf_id)
        print(f"  Done! Model cached locally.")
        return True

    except Exception as e:
        print(f"  Failed: {e}")
        return False


def list_models():
    """Print all available models."""
    print("\n=== Available Models ===\n")

    print("CLASSIFIER MODELS (Layer 2):")
    print(f"  Default: {DEFAULT_CLASSIFIER}\n")
    for key, info in MODELS["classifier"].items():
        auth_note = " [requires HF auth]" if info.get("requires_auth") else ""
        print(f"  {key}{auth_note}")
        print(f"    {info['description']}")
        print(f"    Size: {info['size']} | License: {info['license']}")
        print(f"    HuggingFace: {info['hf_id']}")
        print()

    print("EMBEDDING MODELS (Layer 3):")
    print(f"  Default: {DEFAULT_EMBEDDING}\n")
    for key, info in MODELS["embedding"].items():
        print(f"  {key}")
        print(f"    {info['description']}")
        print(f"    Size: {info['size']} | License: {info['license']}")
        print(f"    HuggingFace: {info['hf_id']}")
        print()


def main():
    parser = argparse.ArgumentParser(
        description="Download models for the prompt injection detector.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s                              Download all default models
  %(prog)s --classifier                 Download classifier only
  %(prog)s --embedding                  Download embedding model only
  %(prog)s --classifier-model protectai-deberta-v3   Use specific classifier
  %(prog)s --list                       Show available models
        """,
    )
    parser.add_argument(
        "--classifier", action="store_true",
        help="Download classifier model only",
    )
    parser.add_argument(
        "--embedding", action="store_true",
        help="Download embedding model only",
    )
    parser.add_argument(
        "--classifier-model", default=DEFAULT_CLASSIFIER,
        help=f"Which classifier to download (default: {DEFAULT_CLASSIFIER})",
    )
    parser.add_argument(
        "--embedding-model", default=DEFAULT_EMBEDDING,
        help=f"Which embedding model to download (default: {DEFAULT_EMBEDDING})",
    )
    parser.add_argument(
        "--list", action="store_true",
        help="List all available models and exit",
    )

    args = parser.parse_args()

    if args.list:
        list_models()
        return

    if not check_dependencies():
        sys.exit(1)

    # If neither --classifier nor --embedding specified, download both
    download_both = not args.classifier and not args.embedding

    results = {}

    if args.classifier or download_both:
        results["classifier"] = download_classifier(args.classifier_model)

    if args.embedding or download_both:
        results["embedding"] = download_embedding(args.embedding_model)

    # Summary
    print("\n=== Summary ===")
    for name, success in results.items():
        status = "OK" if success else "FAILED"
        print(f"  {name}: {status}")

    if all(results.values()):
        print("\nAll models ready. You can now use all detection layers.")
    elif any(results.values()):
        print("\nSome models failed. Layers with missing models will be skipped.")
    else:
        print("\nNo models downloaded. Only Layer 1 (heuristics) will be available.")

    sys.exit(0 if all(results.values()) else 1)


if __name__ == "__main__":
    main()
