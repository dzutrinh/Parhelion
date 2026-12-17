#pragma once

#include "device/device.h"

#include <string>

namespace parhelion {

class MetalDevice;

// parhelion --serve SOCKET (docs/PLAN.md 3.14 step 2, D21): a render server
// for one client, the Blender add-on. Listens on the Unix socket SOCKET,
// takes one connection and exits when it closes (so a crashed client leaves
// no server behind).
//
// Requests and replies are JSON objects, one per line. Every request gets
// one reply, {"ok": true, ...} or {"ok": false, "error": "..."}; "render"
// sends {"event": "progress", ...} lines before its reply.
//   {"cmd": "ping"}                        -> {"ok", "version"}
//   {"cmd": "load", "args": [...]}         the CLI's scene options (app/cli.h),
//                                          e.g. ["--manifest", "m.json", "--spp", "64"]
//                                          -> {"ok", "width", "height", "spp", "film",
//                                              "triangles", "instances", "load_ms", "read_ms", "upload_ms",
//                                              "meshes_cached", "meshes_read", "warnings" (materials
//                                              rendered with their viewport colours)[,
//                                              "structures_reused", "structures_built"]}
//   {"cmd": "update", "camera": {"matrix": [16], "yfov": r}, "width": w, "height": h, "seed": s}
//                                          any of them; the matrix is Blender's camera
//                                          matrix_world, row-major. The camera may add
//                                          the rest of a camera record (scene/blend_data.h
//                                          parse_camera_record: projection, clipping, window)
//                                          and the dof_* keys of a manifest. Clears the samples.
//                                          -> {"ok", "width", "height", "film"}
//   {"cmd": "edit", "args": [...]}          the scene again after an edit (the same options
//                                          as load), keeping the camera, film size and
//                                          seed; meshes in files of their own that did not
//                                          change are not read again, nor their
//                                          acceleration structures rebuilt (Metal)
//                                          -> load's reply
//   {"cmd": "render", "samples": n, "progress_ms": t, "chunk": k, "target_ms": d}
//                                          adds n samples (default: the scene's), k per
//                                          dispatch (default 16, as the CLI); the film is
//                                          updated, with a progress event, every t ms
//                                          (default 250) and at the end; with target_ms,
//                                          samples per dispatch adapt (from 1, up to 64)
//                                          so each takes about d ms. A failed command
//                                          buffer clears the samples and the reply has
//                                          "gpu_error": true, "retryable"
//                                          -> {"ok", "samples", "seconds", "cancelled",
//                                              "dispatch_ms"[, "denoiser", "denoise_ms"]}
//                                          with --denoiser among the load options, a
//                                          finished render is denoised as the CLI does
//   {"cmd": "cancel"}                      only while rendering: the render stops after the
//                                          dispatch in flight and replies cancelled; no reply
//                                          of its own
//   {"cmd": "save", "exr": path, "png": path}  writes the image as the CLI does -> {"ok"}
//   {"cmd": "quit"}                        -> {"ok"}, then the server exits
//
// The film is a file beside the socket (SOCKET.film) the client maps: a
// 64-byte header {char magic[8] = "PHXFILM", uint32 version = 1, width,
// height, channels = 4, samples, target, generation} and width x height
// float32 RGBA pixels, top row first, the accumulation divided by its
// samples. `generation` grows by one after each update, written last. The
// file grows with the film but never shrinks, so a mapping stays readable.
int serve_main(const std::string& socket_path, Device& dev, MetalDevice* mdev);

} // namespace parhelion
