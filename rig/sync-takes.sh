#!/bin/sh
# Copy the recordings between the MacBook and the Linux desktop (ADR 0004).
#
#   rig/sync-takes.sh DESKTOP to-desktop   # this machine's takes onto the desktop
#   rig/sync-takes.sh DESKTOP to-macbook   # the desktop's takes onto this machine
#
# Run on the MacBook. DESKTOP is the desktop as ssh knows it (a host name,
# user@host, or a Host from ~/.ssh/config). Both machines keep the recordings
# in ~/data/speaker-correction/. The copy is
#
#   rsync --archive --checksum -e ssh SOURCE/ DESTINATION/
#
# --checksum compares files by content, not size and time. Nothing is deleted:
# a take the destination holds and the source does not stays where it is. The
# take manifest, rig/takes.toml, is in the repository and travels by Git; this
# copies only the data folder. Exits with rsync's status when the copy fails.
set -u

usage() {
	echo "usage: rig/sync-takes.sh DESKTOP to-desktop|to-macbook" >&2
	exit 2
}

[ "$#" -eq 2 ] || usage
desktop=$1
direction=$2
case $desktop in
	"" | -*) usage ;;
esac

local_data="$HOME/data/speaker-correction/"
remote_data="$desktop:~/data/speaker-correction/"

case $direction in
	to-desktop)
		if [ ! -d "$local_data" ]; then
			echo "sync-takes: there is no data folder at $local_data to copy" >&2
			exit 1
		fi
		source=$local_data
		destination=$remote_data
		;;
	to-macbook)
		mkdir -p "$local_data" || exit 1
		source=$remote_data
		destination=$local_data
		;;
	*) usage ;;
esac

rsync --archive --checksum -e ssh "$source" "$destination"
status=$?
if [ "$status" -ne 0 ]; then
	echo "sync-takes: the copy from $source to $destination failed (rsync exit status $status)" >&2
	exit "$status"
fi
