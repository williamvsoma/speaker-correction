#!/bin/sh
# Pauses Sandcastle in this checkout for a collection session, says whether
# the pause is confirmed, and resumes it (ADR 0004; docs/agents/sandcastle.md).
# Run on the desktop, for example over SSH from the MacBook:
#
#   ssh desktop selfhost/sandcastle/speaker-correction/.sandcastle/collection-control.sh pause --wait 600
#   ssh desktop selfhost/sandcastle/speaker-correction/.sandcastle/collection-control.sh status
#   ssh desktop selfhost/sandcastle/speaker-correction/.sandcastle/collection-control.sh resume
#
# Exit status: 0 paused (pause, status) or resumed (resume); 3 pause pending,
# not confirmed; 4 running, no pause requested (status); 1 failed; 2 usage.
# What each state means is in pausing.mts.
set -eu
cd "$(dirname "$0")/.."

# An SSH command gets no login shell's PATH. ~/.local/bin is where the
# desktop's tools are installed, as in at-home.sh.
export PATH="$HOME/.local/bin:/usr/local/bin:$PATH"
if ! command -v node >/dev/null 2>&1; then
  echo "failed: node is not on the PATH ($PATH), so the pause could not be read or changed." >&2
  exit 1
fi
if [ ! -x node_modules/.bin/tsx ]; then
  echo "failed: node_modules/.bin/tsx is missing in $PWD; run npm install there." >&2
  exit 1
fi
exec node_modules/.bin/tsx .sandcastle/control.mts "$@"
