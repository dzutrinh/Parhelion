#pragma once
// .blend input: the scene is exported by headless Blender
// (tools/blend_to_parhelion.py), which evaluates it exactly as Cycles sees it
// (modifiers, instances, node graphs), into a cache directory:
//   $PARHELION_CACHE (default ~/Library/Caches/parhelion)/blend/<name>-<path hash>/
// The export is reused while it is newer than the .blend and the export
// scripts. Blender is $PARHELION_BLENDER, else
// /Applications/Blender.app/Contents/MacOS/Blender; the scripts are in
// $PARHELION_TOOLS, else the source tree's tools/. Blender runs with
// --factory-startup --disable-autoexec, so scripts inside the .blend do
// not run.

#include <string>

namespace parhelion {

// Sets `manifest` to the exported scene's manifest. Draws a progress bar on
// stderr while Blender runs (one line per stage when stderr is not a
// terminal). `force` re-exports even when the cache is current.
bool blend_to_manifest(const std::string& blend, std::string& manifest, bool force, std::string* error);

} // namespace parhelion
