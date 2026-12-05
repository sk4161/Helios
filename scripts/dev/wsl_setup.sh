#!/usr/bin/env bash
# One-time check and setup of the Helios clone on the local WSL2 hub (docs/wsl_local_hub.md). Run inside the clone:
#   bash scripts/dev/wsl_setup.sh
# Installs nothing, changes only this clone's git hook path, and may be run again at any time.
cd "$(dirname "$0")/../.." || exit 2
bad=0; ok() { echo "ok       $*"; }; no() { echo "MISSING  $*"; bad=1; }
case $PWD in /mnt/*) no "the clone is under /mnt: move it to the Linux file system (~/Helios)";; *) ok "clone in $PWD";; esac
for t in git ssh rsync python3 bwrap; do command -v $t > /dev/null && ok "$t" || no "$t   (sudo apt-get install -y git openssh-client rsync python3 bubblewrap)"; done
command -v agy > /dev/null && ok "agy (Antigravity)" || no "agy: install the Antigravity CLI and sign in"
command -v claude > /dev/null && ok "claude (Claude Code)" || no "claude: install Claude Code and sign in - Opus writes the code"
git config core.hooksPath .githooks && ok "privacy check before commits"
gw=""
for h in kashiwa100 liat300 liat302 liat301; do
  if ssh -o BatchMode=yes -o ConnectTimeout=6 $h 'test -d ~/Helios_abci' < /dev/null 2> /dev/null; then gw=$h; break; fi
done
[ -n "$gw" ] && ok "lab worker ~/Helios_abci reachable through $gw" || no "no lab host reachable with ~/Helios_abci"
r=$(echo '{"toolCall":{"name":"edit_file","args":{"Path":"frozen/x"}}}' | python3 .agents/hooks/guard_pretool.py)
case $r in *'"deny"'*) ok "guard protects frozen/";; *) no "guard did not answer as expected: $r";; esac
[ $bad = 0 ] && echo "READY: start  agy  in this directory" || echo "NOT READY: fix the lines marked MISSING and run this again"
exit $bad
