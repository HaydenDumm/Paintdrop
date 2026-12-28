#!/bin/bash
# improve.sh start            before a job: saves a copy of the skill, shows what the last job asked for
# improve.sh check            after editing the skill: does everything still hold together?
# improve.sh selftest [work]  rebuilds the example from its sources and compares it with the known result (about 4 minutes)
# improve.sh restore <copy>   puts a saved copy back
K="$(cd "$(dirname "$0")/.." && pwd)"; cd "$K" || exit 1; PY="$(ls "/c/Program Files/Blender Foundation/"*/*/python/bin/python.exe 2>/dev/null | sort -V | tail -1)"; [ -n "$PY" ] || PY=python3
case "$1" in
start) mkdir -p history; f="history/$(date +%Y-%m-%d_%H%M).tgz"; tar czf "$f" --exclude=./history --exclude='__pycache__' . && echo "saved $f"; ls -t history/*.tgz | tail -n +13 | while read -r old; do rm -f "$old"; done
  echo; awk '/^## /{n++} n==1' references/runs.md ;;
restore) [ -f "$2" ] || { echo "no such copy: $2"; ls history; exit 1; }; tar xzf "$2" && echo "restored $2" ;;
check) shopt -s nullglob; bad=0; no() { echo "NOT OK: $*"; bad=1; }
  head -1 SKILL.md | grep -q '^---$' && grep -q '^name: game-ready-character$' SKILL.md && grep -q '^description: ' SKILL.md || no "SKILL.md needs its header with name and description"
  [ "$(sed -n 's/^description: //p' SKILL.md | wc -c)" -le 1024 ] || no "description longer than 1024 characters"
  [ "$(wc -l < SKILL.md)" -le 220 ] || no "SKILL.md over 220 lines: move detail into references/"; [ "$(wc -l < references/lessons.md)" -le 170 ] || no "lessons.md over 170 lines: merge or drop entries that a script now handles"
  for f in $(grep -ohE '(scripts|references|templates|examples|godot)/[A-Za-z0-9_./-]+\.[a-z]+' SKILL.md references/*.md | sort -u); do [ -e "$f" ] || no "mentioned but missing: $f"; done
  for f in scripts/*.py templates/*.py examples/*/*.py; do "$PY" -c "import sys; compile(open(sys.argv[1], encoding='utf-8').read(), sys.argv[1], 'exec')" "$f" || no "$f does not compile"; done; for f in scripts/*.sh; do bash -n "$f" || no "$f"; done
  grep -rnIE '[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+\.(com|net|org)|[Uu]sers[/\\][A-Za-z0-9]' --include='*' . --exclude-dir=history --exclude=improve.sh && no "personal data: remove the lines above"
  [ $bad = 0 ] && echo "skill is in order: SKILL.md $(wc -l < SKILL.md) lines, lessons $(wc -l < references/lessons.md), scripts $(ls scripts | wc -l)"; exit $bad ;;
selftest) if [ -f ../../tests/run_tests.py ] && [ ! -d examples ]; then
    # Packaged repository. The full suite builds the demo from its source pictures
    # in its own temporary folder, leaving existing tests/tmp results alone.
    exec "$PY" ../../tests/run_tests.py --full --fresh
  fi
  X="$(ls -d examples/*/expected.txt ../../demo/expected.txt 2>/dev/null | head -1)"; [ -n "$X" ] || { echo "no example with an expected.txt"; exit 1; }; X="$(dirname "$X")"; W="${2:-${TMPDIR:-/tmp}/skill-selftest}"; mkdir -p "$W/out"; SCULPT_WORK="$W" bash scripts/run.sh "$X" script ../../scripts/layerkit.py | grep -E "BAD|BROKEN|layerkit"; SCULPT_WORK="$W" bash scripts/run.sh "$X" script ../../scripts/tailor.py | grep -E "BAD|BROKEN|tailor"; SCULPT_WORK="$W" SCULPT_OUT="$W/out" SCULPT_BLEND="$W/out" LINES_SHOWN=9 bash scripts/run.sh "$X" all && cat "$X/expected.txt" ;;
*) sed -n 2,6p "$0" ;;
esac
