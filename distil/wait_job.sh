#!/usr/bin/env bash
# Polls a distil labs job until it leaves the running/queued state, then prints the final status.
#   distil/wait_job.sh teacher-evaluation <id>
#   distil/wait_job.sh dataset <id>
#   distil/wait_job.sh slm <id>
export PATH="$HOME/.local/bin:$PATH"
kind=$1 id=$2
while true; do
  s=$(distil "$kind" status "$id" 2>&1 | tail -1)
  case "$s" in
    *Running*|*Queued*|*Pending*|*Starting*|*running*|*queued*|*pending*) sleep 30 ;;
    *) echo "$(date +%H:%M) $kind $id: $s"; break ;;
  esac
done
