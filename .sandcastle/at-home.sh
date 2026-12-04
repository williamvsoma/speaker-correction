#!/bin/sh
# Starts a run on the desktop at home, or shows the one that is going
# (docs/agents/sandcastle.md). The run is in the tmux session
# `sandcastle-speaker-correction`, so it goes on when you log out; leave it
# with Ctrl-b d.
set -eu
cd "$(dirname "$0")/.."

# Outside the session: start it, or show it, with this script as its command.
if [ "${1:-}" != in-session ]; then
  exec tmux new-session -A -s sandcastle-speaker-correction "'$PWD/.sandcastle/at-home.sh' in-session"
fi

# Inside it. The environment is set here and not handed to tmux: the shell
# tmux starts a command with sets a PATH of its own. ~/.local/bin is where
# `claude` is installed.
export PATH="$HOME/.local/bin:$PATH"
# No `set -e` from here: the shell after the run keeps what it printed on
# the screen, also when it failed.
set +e
npm run sandcastle
exec "${SHELL:-sh}"
