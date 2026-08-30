#!/usr/bin/env python3
"""Probe that hycore (and hylite) are importable. Exit 0 on success, 1 with MISSING_DEPS."""
import sys

missing = []
for name in ("hylite", "hycore"):
    try:
        __import__(name)
    except ImportError:
        missing.append(name)

if missing:
    print("MISSING_DEPS: " + ", ".join(missing))
    sys.exit(1)

print("SUCCESS: hycore is available.")
print("PYTHON:", sys.executable)
