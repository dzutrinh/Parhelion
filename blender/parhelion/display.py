"""The viewport's display, as Cycles' BlenderDisplayDriver (intern/cycles/blender/display_driver.cpp).

The server converts each frame to half-float RGBA on the GPU (Cycles' film convert) and writes
it into a shared display buffer (app/serve.cpp Display; viewport.DisplayView maps it). Here, as
Cycles' driver does with its pixel buffer and texture:

- update: the frame's pixels go into a GPU storage buffer as they are, with no copy in Python
  (`gpu.types.Buffer` wraps the mapping), like GPU_pixel_buffer;
- a compute shader unpacks them into an RGBA16F texture kept between frames, like
  GPU_texture_update_sub_from_pixel_buffer;
- draw: that texture, through Blender's display space shader (the scene's view transform).

Storage buffers and textures are kept per frame size: navigation frames are smaller, and their
two or three sizes recur.
"""

import gpu

_SHADER = None
_KEEP = 4   # sizes kept (full size, navigation sizes)


def _shader():
    global _SHADER
    if _SHADER is None:
        ci = gpu.types.GPUShaderCreateInfo()
        ci.local_group_size(16, 16)
        ci.storage_buf(0, "uint", "pixels[]", qualifiers={"READ"})
        ci.image(0, "RGBA16F", "FLOAT_2D", "img_out", qualifiers={"WRITE"})
        ci.push_constant("IVEC2", "size")
        ci.compute_source("""
void main()
{
  ivec2 p = ivec2(gl_GlobalInvocationID.xy);
  if (p.x >= size.x || p.y >= size.y) {
    return;
  }
  int i = (p.y * size.x + p.x) * 2;
  imageStore(img_out, p, vec4(unpackHalf2x16(pixels[i]), unpackHalf2x16(pixels[i + 1])));
}
""")
        _SHADER = gpu.shader.create_from_info(ci)
    return _SHADER


class GpuDisplay:
    def __init__(self):
        self.ssbos = {}      # bytes -> GPUStorageBuf
        self.textures = {}   # (w, h) -> GPUTexture
        self.texture = None  # the newest frame's

    @staticmethod
    def _cached(cache, key, make):
        v = cache.get(key)
        if v is None:
            if len(cache) >= _KEEP:
                cache.pop(next(iter(cache)))
            v = cache[key] = make()
        return v

    def update(self, width, height, pixels):
        """pixels: a buffer of at least width * height half4 values (rows bottom first)."""
        n = (width * height * 8 + 15) // 16 * 16   # storage buffers are padded to 16 bytes
        mv = memoryview(pixels)[:n].cast("I")
        buf = gpu.types.Buffer("UINT", n // 4, mv)
        ssbo = self.ssbos.get(n)
        if ssbo is None:
            ssbo = self._cached(self.ssbos, n, lambda: gpu.types.GPUStorageBuf(buf))
        else:
            ssbo.update(buf)
        tex = self._cached(self.textures, (width, height),
                           lambda: gpu.types.GPUTexture((width, height), format="RGBA16F"))
        sh = _shader()
        sh.bind()
        sh.uniform_int("size", (width, height))
        sh.image("img_out", tex)
        sh.storage_block("pixels", ssbo)
        gpu.compute.dispatch(sh, (width + 15) // 16, (height + 15) // 16, 1)
        self.texture = tex

    def free(self):
        self.ssbos.clear()
        self.textures.clear()
        self.texture = None
