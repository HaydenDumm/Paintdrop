#!/bin/bash
# ask_codex.sh <character folder> <work folder> [model] [effort] ["extra wish"]
# Optional, only when the person allows it (the pictures go to OpenAI): Codex looks at the canvas and writes dots.json. One call, nothing saved on its side, no tools needed.
HERE="$(cd "$(dirname "$0")" && pwd)"; CH="$1"; W="$2"; M="${3:-gpt-6.3-astra}"; E="${4:-medium}"
CX="${CODEX:-$(command -v codex || ls -d ~/.vscode/extensions/openai.chatgpt-*/bin/*/codex.exe 2>/dev/null | sort -V | tail -1)}"; [ -x "$CX" ] || { echo "no Codex here"; exit 1; }
[ -f "$W/canvas_all.png" ] || { echo "run the canvas stage first"; exit 1; }; win() { cygpath -m "$1" 2>/dev/null || echo "$1"; }; T="$(mktemp -d)"
{ echo "You place dots on a character's pictures; a script turns them into a 3D model. Do not run any command and do not read files: everything you need is here. Attached: canvas_all.png (front, side, back on the numbered grid) and canvas_head.png (the head, larger). Current dots.json: $(head -c 6000 "$CH/dots.json")"; echo; cat "$HERE/../references/dots.md"; echo
  echo "Write the whole dots.json for this character: every body part, garment, hair lock and accessory you can see, 40-80 parts, using mirror wherever both sides are alike. Keep height, head and pictures as they are. Compact: one part per line, whole numbers. ${5:-}"; echo "Answer with the JSON only."; } > "$T/prompt.txt"
"$CX" exec --ignore-user-config --ephemeral --skip-git-repo-check -s read-only -C "$(win "$T")" -m "$M" -c model_reasoning_effort="$E" --json -o "$(win "$T/answer.txt")" -i "$(win "$W/canvas_all.png")" -i "$(win "$W/canvas_head.png")" - < "$T/prompt.txt" > "$T/events.txt" 2> "$T/err.txt"; r=$?
grep -o '"usage":{[^}]*}' "$T/events.txt" | tail -1; [ $r = 0 ] && [ -s "$T/answer.txt" ] || { echo "Codex failed ($r)"; tail -5 "$T/err.txt"; grep -i error "$T/events.txt" | tail -3 | cut -c1-400; exit 1; }
sed -e 's/^```json//' -e 's/^```$//' "$T/answer.txt" > "$W/dots_codex.json"; echo "answer: $W/dots_codex.json ($(wc -c < "$W/dots_codex.json") characters). Check it, then copy it to $CH/dots.json"; rm -rf "$T"
