#!/bin/sh
# Start Avatar Cam from the unpacked folder.
set -eu
dir=$(CDPATH= cd -- "$(dirname "$0")" && pwd)
export AVATAR_CAM_ASSETS="${AVATAR_CAM_ASSETS:-$dir/assets}"
exec "$dir/avatar-cam" "$@"
