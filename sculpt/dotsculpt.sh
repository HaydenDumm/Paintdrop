#!/bin/bash
# Runs dotsculpt.py with any Python 3 there is, or with the one that comes with Blender.
HERE="$(cd "$(dirname "$0")" && pwd)"; PY="$(ls "/c/Program Files/Blender Foundation/"*/*/python/bin/python.exe /Applications/Blender*.app/Contents/Resources/*/python/bin/python3* /opt/blender*/*/python/bin/python3* 2>/dev/null | sort -V | tail -1)"
exec "${PY:-python3}" "$(cygpath -m "$HERE/dotsculpt.py" 2>/dev/null || echo "$HERE/dotsculpt.py")" "$@"
