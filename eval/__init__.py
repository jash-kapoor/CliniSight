"""CliniSight Evaluation Package."""

import socket

# Prefer IPv4 on environments where IPv6 routes drop packets
_orig_getaddrinfo = socket.getaddrinfo

def _getaddrinfo_v4(host, port, family=0, type=0, proto=0, flags=0):
    try:
        return _orig_getaddrinfo(host, port, socket.AF_INET, type, proto, flags)
    except Exception:
        return _orig_getaddrinfo(host, port, family, type, proto, flags)

socket.getaddrinfo = _getaddrinfo_v4

from eval.harness import EvaluationHarness

__all__ = ["EvaluationHarness"]
