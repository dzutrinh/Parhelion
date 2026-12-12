#!/bin/sh
# Installs the Blender add-on (blender/parhelion) into Blender and points it at a Parhelion
# renderer, both found automatically, so PARHELION is ready as a render engine.
#
# Usage: tools/install_addon.sh [--blender PATH] [--renderer PATH] [--bundle] [--force]
#   --blender PATH   the Blender executable (default: $BLENDER, else the newest Blender 5.3 or
#                    later in /Applications, ~/Applications or anywhere Spotlight finds one)
#   --renderer PATH  the parhelion executable (default: $PARHELION_BINARY, else this checkout's
#                    build/parhelion, else parhelion on PATH, in /opt/homebrew/bin,
#                    /usr/local/bin or ~/.local/bin)
#   --bundle         copy the renderer into the add-on instead of recording its path (a
#                    recorded path picks up a rebuilt renderer without reinstalling)
#   --force          install while Blender is running (when it quits it may save preferences
#                    that leave the add-on disabled; enable it in Preferences > Add-ons then)
#
# It installs into Blender's user_default extension repository and enables the add-on, which
# writes Blender's user preferences. The add-on's own preference (Renderer) still overrides the
# path found here.
set -eu

root=$(cd "$(dirname "$0")/.." && pwd)
blender=${BLENDER:-}
renderer=${PARHELION_BINARY:-}
bundle=0
force=0
while [ $# -gt 0 ]; do
    case "$1" in
    --blender) blender=$2; shift ;;
    --renderer) renderer=$2; shift ;;
    --bundle) bundle=1 ;;
    --force) force=1 ;;
    -h | --help) sed -n '2,19p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
    esac
    shift
done

# --- Blender: the newest 5.3 or later.
app_version() { # Blender.app -> its version, e.g. 5.3.1
    /usr/libexec/PlistBuddy -c 'Print :CFBundleShortVersionString' "$1/Contents/Info.plist" 2>/dev/null || true
}
at_least_5_3() { # version -> success if >= 5.3
    echo "$1" | awk -F. '{ exit !($1 > 5 || ($1 == 5 && $2 >= 3)) }'
}
if [ -z "$blender" ]; then
    best= best_v=
    apps=$(printf '%s\n' /Applications/Blender*.app "$HOME"/Applications/Blender*.app
        mdfind "kMDItemCFBundleIdentifier == 'org.blenderfoundation.blender'" 2>/dev/null || true)
    while IFS= read -r app; do
        [ -x "$app/Contents/MacOS/Blender" ] || continue
        v=$(app_version "$app")
        [ -n "$v" ] && at_least_5_3 "$v" || continue
        if [ -z "$best" ] || [ "$(printf '%s\n%s\n' "$best_v" "$v" | sort -t. -k1,1n -k2,2n -k3,3n | tail -1)" = "$v" ]; then
            best=$app best_v=$v
        fi
    done <<EOF
$apps
EOF
    [ -n "$best" ] || { echo "no Blender 5.3 or later found; pass --blender PATH" >&2; exit 1; }
    blender="$best/Contents/MacOS/Blender"
fi
[ -x "$blender" ] || { echo "Blender not found at $blender" >&2; exit 1; }
echo "Blender:  $blender"

# --- The renderer.
is_parhelion() { # path -> success if it is a working parhelion executable
    [ -f "$1" ] && [ -x "$1" ] && "$1" --help 2>&1 | grep -q '^usage: parhelion'
}
if [ -z "$renderer" ]; then
    for cand in "$root/build/parhelion" "$(command -v parhelion 2>/dev/null || true)" \
        /opt/homebrew/bin/parhelion /usr/local/bin/parhelion "$HOME/.local/bin/parhelion"; do
        if [ -n "$cand" ] && is_parhelion "$cand"; then renderer=$cand; break; fi
    done
    [ -n "$renderer" ] || { echo "no parhelion renderer found: build it (cmake --build build) or pass --renderer PATH" >&2; exit 1; }
fi
case "$renderer" in /*) ;; *) renderer="$(pwd)/$renderer" ;; esac
is_parhelion "$renderer" || { echo "$renderer is not a working parhelion executable" >&2; exit 1; }
echo "Renderer: $renderer"

# --- Blender must not be running: it keeps its own copy of the preferences.
if [ "$force" = 0 ] && pgrep -x Blender >/dev/null 2>&1; then
    echo "Blender is running: quit it first (or pass --force and enable the add-on in Preferences > Add-ons)" >&2
    exit 1
fi

# --- Package and install. No --factory-startup here: enabling saves the user's preferences,
# and factory settings would overwrite them.
out=$(mktemp -d "${TMPDIR:-/tmp}/parhelion_install.XXXXXX")
trap 'rm -rf "$out"' EXIT
if [ "$bundle" = 1 ]; then
    if [ "$renderer" != "$root/build/parhelion" ]; then
        echo "--bundle packs build/parhelion; for another renderer leave --bundle off" >&2
        exit 2
    fi
    zip=$(BLENDER="$blender" "$root/tools/package_addon.sh" --out "$out" | tail -1)
else
    zip=$(BLENDER="$blender" "$root/tools/package_addon.sh" --link "$renderer" --out "$out" | tail -1)
fi
"$blender" --command extension install-file -r user_default --enable "$zip"

# --- Check: the add-on loads and finds the renderer (reads only; saves nothing).
check=$(mktemp "${TMPDIR:-/tmp}/parhelion_check.XXXXXX")
cat >"$check" <<'PY'
import importlib, sys
import addon_utils
mods = [m.__name__ for m in addon_utils.modules() if m.__name__.endswith(".parhelion")]
on = [n for n in mods if addon_utils.check(n)[1]]
if not on:
    print("PARHELION_CHECK add-on not enabled", mods)
    sys.exit(1)
engine = importlib.import_module(on[0] + ".engine")
print("PARHELION_CHECK ok", on[0], engine.binary_path())
PY
result=$(env -u PARHELION_BINARY "$blender" -b --python-exit-code 1 --python "$check" 2>&1 | grep '^PARHELION_CHECK' || true)
rm -f "$check"
case "$result" in
"PARHELION_CHECK ok"*) echo "Installed: ${result#PARHELION_CHECK ok }" ;;
*) echo "installed, but the check failed: ${result:-no output}" >&2; exit 1 ;;
esac
echo "Done: pick PARHELION as the render engine in Blender's Render Properties."
