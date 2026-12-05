#!/bin/bash
# ONE gate for every status / submit command sent to ABCI from this machine, whoever sends it: waits until at least
# 125 s have passed since the last gated command (CLAUDE.md: one ssh command every 2 minutes at most), then runs the
# command over the shared connection.   scripts/dev/abci_gate.sh "remote command"
# Bulk copies (rsync over the same ControlMaster connection) are not gated; polling and qsub / qstat / qdel are.
S=/tmp/abci_gate_$USER.stamp; L=/tmp/abci_gate_$USER.lock
exec 9>"$L"; flock 9
last=$(cat "$S" 2>/dev/null || echo 0); now=$(date +%s); w=$((125 - (now - last)))
[ "$w" -gt 0 ] && sleep "$w"
date +%s > "$S"
ssh -o ControlMaster=auto -o ControlPath=$HOME/.ssh/cm-%r@%h:%p -o ControlPersist=10m -o BatchMode=yes -o ConnectTimeout=30 abci "$@"
