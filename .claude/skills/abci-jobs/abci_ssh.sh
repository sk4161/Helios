#!/bin/bash
# ssh to ABCI over one shared connection (ControlMaster), as the coordinator asked: bash logs/dl/abci_ssh.sh "command"
exec ssh -o ControlMaster=auto -o ControlPath=$HOME/.ssh/cm-%r@%h:%p -o ControlPersist=10m -o BatchMode=yes -o ConnectTimeout=30 abci "$@"
