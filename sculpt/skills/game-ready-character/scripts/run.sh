#!/bin/bash
# run.sh <character folder> <stage> [more]      stages: load survey face joints prep bake paint tips rig measure all | look ... | script <file in the character folder> | tile <out.png> <columns> <every nth pixel> pictures...
# Work files (big, can be deleted) go to $SCULPT_WORK, else <temp>/sculpt-<name of the character folder>.
HERE="$(cd "$(dirname "$0")" && pwd)"; B="${BLENDER:-$(ls -d "/c/Program Files/Blender Foundation/"*/blender.exe 2>/dev/null | sort -V | tail -1)}"; [ -n "$B" ] || B=blender
CH="$(cd "$1" && pwd)" || exit 1; stage="$2"; shift 2; W="${SCULPT_WORK:-${TMPDIR:-/tmp}/sculpt-$(basename "$CH")}"; mkdir -p "$W"
win() { cygpath -m "$1" 2>/dev/null || echo "$1"; }; HERE="$(win "$HERE")"; CH="$(win "$CH")"; W="$(win "$W")"; TIMES="$W/times.txt"
one() { # name, script, args: quiet unless it fails; keeps a log and the time taken
  local n="$1" s="$2"; shift 2; local t0=$SECONDS
  PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$HERE" "$B" -b --factory-startup --python-use-system-env --python-exit-code 1 --python "$s" -- "$CH" "$W" "$@" > "$W/$n.log" 2>&1; local r=$?
  grep -vE '^(Blender ([0-9]|quit)|Read prefs|Fra:|Saved: |Info: |Time: |$)|\| Saved: | INFO: |^INFO |DeprecationWarning|use_nodes = True' "$W/$n.log" | tail -n "${LINES_SHOWN:-45}"; echo "$n $((SECONDS - t0)) s" | tee -a "$TIMES"; [ $r = 0 ] || { echo "FAILED: $n  (log: $W/$n.log)"; return 1; }; }
do_stage() { case "$1" in
  brief|guide|profile) one "$1" "$HERE/direction.py" "$@" ;;
  load) one load "$HERE/load.py" ;;
  survey) one survey "$HERE/look.py" survey ;;
  face) one face "$HERE/look.py" face ;;
  look) shift; one look "$HERE/look.py" view "$@" ;;
  joints) one joints "$HERE/joints.py" "${2:-propose}" ;;
  script) one "$(basename "$2" .py)" "$CH/$2" ;; # a script of the character itself, e.g. one that takes loose parts out of the source
  dots) shift; if [ "$1" = clean ]; then # from the finished base into the clean-up: settings and paint written from the dots, joints measured and pasted in
      [ -f "$CH/character.py" ] || cp "$CH/character_draft.py" "$CH/character.py"; [ -f "$CH/paint.py" ] || cp "$CH/paint_draft.py" "$CH/paint.py"; rm -f "$W/tidy.npy"; do_stage load && do_stage joints || return 1
      if grep -q '^# JOINTS = dict(\.\.\.)' "$CH/character.py"; then sed -n '/^JOINTS = dict(/,/)$/p' "$W/joints.log" | tr -d '\r' > "$W/joints.txt"; sed -i -e "/^# JOINTS = dict(\.\.\.)/{r $(cygpath -u "$W/joints.txt" 2>/dev/null || echo "$W/joints.txt")
d}" "$CH/character.py"; fi; do_stage face; return; fi; one "dots_${1:-show}" "$HERE/dots.py" "$@" ;; # optional first part: a base model from a picture (references/dots.md)
  tile) shift; one tile "$HERE/tile.py" "$@" ;;
  sheet) shift; one sheet "$HERE/dots.py" widths rig "$@" ;;
  prep|bake|tips|rig|measure|style|clips) local s="$1"; shift; one "$s" "$HERE/$s.py" "$@" ;;
  paint) if [ -f "$CH/paint.py" ]; then one paint "$CH/paint.py"; else one paint "$HERE/paint.py"; fi ;;
  first) do_stage load && { do_stage survey & do_stage joints; wait; } ;;
  all) [ -f "$W/high.npz" ] || do_stage load || return 1; [ -f "$W/fingers.npy" ] || do_stage joints || return 1; do_stage prep && do_stage bake && do_stage paint && do_stage rig && do_stage measure ;;
  *) echo "unknown stage $1"; return 1 ;; esac; }
do_stage "$stage" "$@"; r=$?; rm -f "$W"/_shot*.png; echo "work folder: $W"; exit $r
