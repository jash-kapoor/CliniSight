"""CLI runner for CliniSight evaluation harness.

Usage:
    python -m eval.run --quick       # Run benchmark in quick mode (6 documents, 1 run)
    python -m eval.run --full        # Run full benchmark (12 documents, multiple runs)
    python -m eval.run --estimate    # Display estimated API call count and runtime
"""

from __future__ import annotations

import argparse
import socket
import sys
from pathlib import Path

# Prefer IPv4 on systems where IPv6 routes time out (e.g. macOS dual-stack misconfiguration)
_orig_getaddrinfo = socket.getaddrinfo

def _getaddrinfo_v4(host, port, family=0, type=0, proto=0, flags=0):
    try:
        return _orig_getaddrinfo(host, port, socket.AF_INET, type, proto, flags)
    except Exception:
        return _orig_getaddrinfo(host, port, family, type, proto, flags)

socket.getaddrinfo = _getaddrinfo_v4

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from eval.harness import EvaluationHarness


def main() -> None:
    parser = argparse.ArgumentParser(description="CliniSight Multi-Model Evaluation Harness")
    parser.add_argument(
        "--quick",
        action="store_true",
        default=True,
        help="Quick mode: evaluates 6 documents (3 clean, 3 degraded) in 1 run.",
    )
    parser.add_argument(
        "--full",
        action="store_true",
        help="Full mode: evaluates all 12 documents with 3 consistency runs.",
    )
    parser.add_argument(
        "--estimate",
        action="store_true",
        help="Print estimated API call count and runtime without executing.",
    )

    args = parser.parse_args()

    mode = "full" if args.full else "quick"

    harness = EvaluationHarness()

    if args.estimate:
        calls = harness.estimate_calls(mode=mode)
        est_min = (calls * 1.5) / 60.0
        print(f"Mode: {mode.upper()}")
        print(f"Active Models: {len(harness.providers)}")
        for p in harness.providers:
            print(f"  - {p.label} ({p.model_id})")
        print(f"Estimated LLM API Calls: ~{calls}")
        print(f"Estimated Runtime: ~{est_min:.1f} minutes")
        sys.exit(0)

    # Run the benchmark
    harness.run_eval(mode=mode)


if __name__ == "__main__":
    main()
