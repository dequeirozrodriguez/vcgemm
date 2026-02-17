#!/bin/bash
# test_clean_install.sh — Verify vcgemm builds and works from scratch
#
# Usage: bash scripts/test_clean_install.sh
#
# Prerequisites: gcc, make, python3, numpy

set -e

echo "╔══════════════════════════════════════════════════════════╗"
echo "║  vcgemm v0.1.0 — Clean Install Test                    ║"
echo "╚══════════════════════════════════════════════════════════╝"
echo

# 1. Check prerequisites
echo "── Checking prerequisites ──────────────────────────────"
command -v gcc >/dev/null 2>&1 || { echo "ERROR: gcc not found"; exit 1; }
command -v make >/dev/null 2>&1 || { echo "ERROR: make not found"; exit 1; }
command -v python3 >/dev/null 2>&1 || { echo "ERROR: python3 not found"; exit 1; }
python3 -c "import numpy" 2>/dev/null || { echo "ERROR: numpy not installed"; exit 1; }
echo "  gcc: $(gcc --version | head -1)"
echo "  make: $(make --version | head -1)"
echo "  python3: $(python3 --version)"
echo "  numpy: $(python3 -c 'import numpy; print(numpy.__version__)')"
echo

# 2. Clean build
echo "── Building from source ──────────────────────────────"
make clean 2>/dev/null || true
make all
echo "  libvcgemm.so: $(ls -lh build/libvcgemm.so | awk '{print $5}')"
echo

# 3. Run tests
echo "── Running test suite ──────────────────────────────"
make test
echo

# 4. Python verification
echo "── Python verification ──────────────────────────────"
PYTHONPATH=python python3 -m vcgemm info
echo
PYTHONPATH=python python3 -m vcgemm verify -n 256
PYTHONPATH=python python3 -m vcgemm verify -n 256 --fp64
echo

# 5. Quick benchmark
echo "── Quick benchmark ──────────────────────────────"
PYTHONPATH=python python3 -m vcgemm bench -s 256,512,1024 -i 10
echo

echo "╔══════════════════════════════════════════════════════════╗"
echo "║  Clean install test PASSED                              ║"
echo "╚══════════════════════════════════════════════════════════╝"
