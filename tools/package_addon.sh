#!/bin/sh
# Packages the Blender add-on (blender/parhelion) into an extension zip that Blender installs
# with Edit > Preferences > Get Extensions > Install from Disk, or with
#   Blender --command extension install-file -r user_default -e <zip>
#
# Usage: tools/package_addon.sh [--no-binary | --link PATH] [--out DIR]
#   --no-binary  leave the renderer out; the add-on then needs its path in the add-on's
#                preferences or $PARHELION_BINARY
#   --link PATH  leave the renderer out and record PATH (absolute) for the add-on to run
#                (install.json; tools/install_addon.sh uses this)
#   --out DIR    where the zip goes (default: build/addon)
#
# By default the built renderer (build/parhelion) goes in as bin/parhelion, so the zip works on
# its own. Set $BLENDER to use another Blender (default: /Applications/Blender.app).
set -eu

root=$(cd "$(dirname "$0")/.." && pwd)
blender=${BLENDER:-/Applications/Blender.app/Contents/MacOS/Blender}
out="$root/build/addon"
binary=1
link=
while [ $# -gt 0 ]; do
    case "$1" in
    --no-binary) binary=0 ;;
    --link) binary=0; link=$2; shift ;;
    --out) out=$2; shift ;;
    -h | --help) sed -n '2,14p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
    esac
    shift
done
[ -x "$blender" ] || { echo "Blender not found at $blender (set \$BLENDER)" >&2; exit 1; }

stage=$(mktemp -d "${TMPDIR:-/tmp}/parhelion_addon.XXXXXX")
trap 'rm -rf "$stage"' EXIT
mkdir -p "$stage/parhelion" "$out"
# The add-on's own files, without caches or hidden files.
(cd "$root/blender/parhelion" && find . -type f ! -path '*/__pycache__/*' ! -name '.*' ! -name '*.pyc' |
    while read -r f; do mkdir -p "$stage/parhelion/$(dirname "$f")"; cp -p "$f" "$stage/parhelion/$f"; done)
if [ "$binary" = 1 ]; then
    [ -x "$root/build/parhelion" ] || { echo "build/parhelion is missing: build it first, or pass --no-binary" >&2; exit 1; }
    mkdir -p "$stage/parhelion/bin"
    cp -p "$root/build/parhelion" "$stage/parhelion/bin/parhelion"
fi
if [ -n "$link" ]; then
    case "$link" in /*) ;; *) echo "--link needs an absolute path" >&2; exit 2 ;; esac
    printf '{"renderer": "%s"}\n' "$(printf '%s' "$link" | sed 's/\\/\\\\/g; s/"/\\"/g')" >"$stage/parhelion/install.json"
fi

"$blender" --factory-startup --command extension validate "$stage/parhelion"
"$blender" --factory-startup --command extension build --source-dir "$stage/parhelion" --output-dir "$out"
version=$(sed -n 's/^version = "\(.*\)"/\1/p' "$root/blender/parhelion/blender_manifest.toml")
zip="$out/parhelion-$version.zip"
[ -f "$zip" ] || { echo "no zip at $zip" >&2; exit 1; }
echo "$zip"
