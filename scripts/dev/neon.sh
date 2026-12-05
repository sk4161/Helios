#!/bin/bash
# Ask Gemini 4 Neon through the Antigravity CLI (agy) and print the answer.
#   scripts/dev/neon.sh "PROMPT" [FILE|DIR ...]      EFFORT=low|medium|high|xhigh (default high)
#   NEON_OUTPUT=json|stream-json: agy's --output-format (default plain text)
# Neon sees only copies of what is named here (of a DIR: its git-tracked files); all of it goes to Google.
# agy reads and writes anywhere without asking, even with --sandbox (tried 2026-12-04), hence bwrap:
# the home directory is hidden except agy and its own login and state (~/.gemini).
set -euo pipefail
[ $# -ge 1 ] || { sed -n '2,4p' "$0"; exit 2; }
prompt=$1; shift
root=$(git rev-parse --show-toplevel 2>/dev/null || pwd)
dir=$(mktemp -d "${TMPDIR:-/tmp}/neon.XXXXXX")
trap 'rm -rf "$dir"' EXIT
put() {  # source, path below the work directory
  if [ -e "$dir/$2" ] || [ -L "$dir/$2" ]; then echo "given twice: $2" >&2; exit 2; fi
  mkdir -p "$dir/$(dirname -- "$2")"; cp $3 -- "$1" "$dir/$2"
}
names=""
for f in "$@"; do
  full=$(realpath -- "$f")
  case $full in "$root") rel=. ;; "$root"/*) rel=${full#"$root"/} ;; *) rel=$(basename "$full") ;; esac
  if [ -d "$full" ]; then
    n=0
    while IFS= read -r -d '' t; do
      [ -f "$root/$t" ] || [ -L "$root/$t" ] || continue  # deleted files, submodules
      put "$root/$t" "$t" -P; n=$((n + 1))
    done < <(git -C "$root" ls-files -z -- "$full")
    [ $n -gt 0 ] || { echo "no tracked files in $f" >&2; exit 2; }
    rel="$rel/ ($n files)"
  else
    put "$full" "$rel" -L
  fi
  names+="
- $rel"
done
[ -z "$names" ] || prompt="Material, in the current directory /work:$names

$prompt"
args=(--unshare-all --share-net --die-with-parent --new-session --clearenv
  --ro-bind /usr /usr --symlink usr/bin /bin --symlink usr/lib /lib --symlink usr/lib64 /lib64
  --proc /proc --dev /dev --tmpfs /tmp --tmpfs "$HOME"
  --ro-bind "$(realpath "$(command -v agy)")" "$HOME/.local/bin/agy" --bind "$HOME/.gemini" "$HOME/.gemini"
  --bind "$dir" /work --chdir /work
  --setenv HOME "$HOME" --setenv PATH "$HOME/.local/bin:/usr/bin" --setenv LANG C.UTF-8 --setenv TERM dumb)
for e in /etc/resolv.conf /etc/nsswitch.conf /etc/ssl /etc/ca-certificates; do
  [ ! -e "$e" ] || args+=(--ro-bind "$(realpath "$e")" "$e")
done
timeout "${NEON_TIMEOUT:-540}" bwrap "${args[@]}" \
  agy --model "gemini-4-neon-${EFFORT:-high}" --sandbox ${NEON_OUTPUT:+--output-format "$NEON_OUTPUT"} -p "$prompt" < /dev/null
