#!/bin/sh
# Moves Parhelion's caches to the Trash (regenerated on the next render):
# ~/Library/Caches/parhelion (pipeline archives, blend exports, sky tables) and the
# build tree's blend_cache. Run with no Parhelion render, test or viewport running.
# Empty the Trash to free the space.
set -e
stamp=$(date +%Y%m%d-%H%M%S)
root=$(cd "$(dirname "$0")/.." && pwd)
for d in "$HOME/Library/Caches/parhelion" "$root/build/blend_cache"; do
    if [ -e "$d" ]; then
        du -sh "$d"
        mv "$d" "$HOME/.Trash/parhelion-$(basename "$d")-$stamp"
    fi
done
echo "moved to the Trash; empty it to free the space"
