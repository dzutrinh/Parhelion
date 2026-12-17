#include "film/denoise.h"

#include "film/exr.h"
#include "film/parhelion_denoise.h"

#include <dlfcn.h>
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>

#include <cerrno>

#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <map>

extern char** environ;

namespace parhelion {

namespace {

namespace fs = std::filesystem;
using kernel::float3;

void set_error(std::string* error, const std::string& msg)
{
    if (error)
        *error = msg;
}

// --------------------------------------------------------------------------
// Open Image Denoise, through its C API resolved with dlsym (no headers or
// libraries at build time). Enum values from OIDN 2.x's oidn.h.

constexpr int kOidnDeviceDefault = 0;
constexpr int kOidnFormatFloat3 = 3;
constexpr int kOidnErrorNone = 0;

struct OidnApi {
    void* lib = nullptr;
    void* (*newDevice)(int) = nullptr;
    void (*commitDevice)(void*) = nullptr;
    int (*getDeviceError)(void*, const char**) = nullptr;
    void (*releaseDevice)(void*) = nullptr;
    void* (*newBuffer)(void*, size_t) = nullptr;
    void (*writeBuffer)(void*, size_t, size_t, const void*) = nullptr;
    void (*readBuffer)(void*, size_t, size_t, void*) = nullptr;
    void (*releaseBuffer)(void*) = nullptr;
    void* (*newFilter)(void*, const char*) = nullptr;
    void (*setFilterImage)(void*, const char*, void*, int, size_t, size_t, size_t, size_t, size_t) = nullptr;
    void (*unsetFilterImage)(void*, const char*) = nullptr;
    void (*setFilterBool)(void*, const char*, bool) = nullptr;
    void (*setFilterInt)(void*, const char*, int) = nullptr;
    void (*commitFilter)(void*) = nullptr;
    void (*executeFilter)(void*) = nullptr;
    void (*releaseFilter)(void*) = nullptr;

    bool load(const std::string& path, std::string* error)
    {
        lib = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
        if (!lib) {
            set_error(error, std::string("oidn: cannot load ") + path + ": " + dlerror());
            return false;
        }
        bool ok = true;
        auto sym = [&](auto& fn, const char* name) {
            fn = reinterpret_cast<std::remove_reference_t<decltype(fn)>>(dlsym(lib, name));
            if (!fn) {
                ok = false;
                set_error(error, std::string("oidn: ") + path + " has no " + name);
            }
        };
        sym(newDevice, "oidnNewDevice");
        sym(commitDevice, "oidnCommitDevice");
        sym(getDeviceError, "oidnGetDeviceError");
        sym(releaseDevice, "oidnReleaseDevice");
        sym(newBuffer, "oidnNewBuffer");
        sym(writeBuffer, "oidnWriteBuffer");
        sym(readBuffer, "oidnReadBuffer");
        sym(releaseBuffer, "oidnReleaseBuffer");
        sym(newFilter, "oidnNewFilter");
        sym(setFilterImage, "oidnSetFilterImage");
        sym(unsetFilterImage, "oidnUnsetFilterImage");
        sym(setFilterBool, "oidnSetFilterBool");
        sym(setFilterInt, "oidnSetFilterInt");
        sym(commitFilter, "oidnCommitFilter");
        sym(executeFilter, "oidnExecuteFilter");
        sym(releaseFilter, "oidnReleaseFilter");
        return ok;
    }
};

std::string find_oidn(const std::string& given)
{
    if (!given.empty())
        return given;
    if (const char* env = std::getenv("PARHELION_OIDN"); env && *env)
        return env;
    for (const char* p : {"/Applications/Blender.app/Contents/Resources/lib/libOpenImageDenoise.dylib",
                          "/opt/homebrew/lib/libOpenImageDenoise.dylib", "/usr/local/lib/libOpenImageDenoise.dylib"})
        if (fs::exists(p))
            return p;
    return {};
}

class OidnDenoiser final : public Denoiser {
public:
    OidnApi api;
    void* device = nullptr;
    std::string path;

    // Filters and buffers are kept between calls, as Cycles' OIDN denoiser
    // (denoiser_oidn.cpp: one filter, committed again only for a new size):
    // a new filter compiles its network, ~100 ms per call in the viewport.
    std::map<std::string, void*> filters;
    void* bufs[4] = {}; // color, albedo, normal, result
    size_t buf_bytes = 0;

    ~OidnDenoiser() override
    {
        for (auto& f : filters)
            api.releaseFilter(f.second);
        for (void* b : bufs)
            if (b)
                api.releaseBuffer(b);
        if (device)
            api.releaseDevice(device);
        // The library stays loaded: OIDN keeps threads and statics alive.
    }

    std::string name() const override { return "oidn (" + path + ")"; }

    bool check(std::string* error)
    {
        const char* msg = nullptr;
        if (api.getDeviceError(device, &msg) == kOidnErrorNone)
            return true;
        set_error(error, std::string("oidn: ") + (msg ? msg : "error"));
        return false;
    }

    // Runs the RT filter. `inputs`: (image name, buffer) pairs; clean_aux:
    // the albedo / normal inputs are already denoised.
    bool run(std::initializer_list<std::pair<const char*, void*>> inputs, void* output, unsigned w, unsigned h,
             bool hdr, bool clean_aux, DenoiseSettings::Quality quality, std::string* error)
    {
        std::string key = std::to_string(int(hdr)) + std::to_string(int(clean_aux)) + std::to_string(int(quality));
        for (auto [name, buf] : inputs)
            key += std::string(":") + name + (buf == output ? "=out" : "");
        void*& filter = filters[key];
        if (!filter) {
            filter = api.newFilter(device, "RT");
            if (!filter) {
                filters.erase(key);
                return check(error);
            }
            api.setFilterBool(filter, "hdr", hdr);
            api.setFilterBool(filter, "cleanAux", clean_aux);
            // Cycles' denoiser_oidn_base.cpp: OIDN_QUALITY_FAST 4, BALANCED 5, HIGH 6.
            api.setFilterInt(filter, "quality",
                             quality == DenoiseSettings::Fast ? 4 : quality == DenoiseSettings::Balanced ? 5 : 6);
        }
        for (auto [name, buf] : inputs)
            api.setFilterImage(filter, name, buf, kOidnFormatFloat3, w, h, 0, sizeof(float3), 0);
        api.setFilterImage(filter, "output", output, kOidnFormatFloat3, w, h, 0, sizeof(float3), 0);
        api.commitFilter(filter); // cheap unless the size changed
        bool ok = check(error);
        if (ok) {
            api.executeFilter(filter);
            ok = check(error);
        }
        return ok;
    }

    bool denoise(const DenoiseImages& in, std::vector<float3>& out, std::string* error) override
    {
        unsigned w = in.width, h = in.height;
        size_t bytes = size_t(w) * h * sizeof(float3);
        bool has_albedo = !in.albedo.empty(), has_normal = !in.normal.empty();
        if (has_normal && !has_albedo) {
            set_error(error, "oidn: a normal guide needs an albedo guide too");
            return false;
        }
        if (bytes > buf_bytes || !bufs[0]) {
            for (void*& b : bufs) {
                if (b)
                    api.releaseBuffer(b);
                b = api.newBuffer(device, bytes);
            }
            buf_bytes = bytes;
        }
        void* color = bufs[0];
        void* albedo = has_albedo ? bufs[1] : nullptr;
        void* normal = has_normal ? bufs[2] : nullptr;
        void* result = bufs[3];
        bool ok = check(error) && color && result && bufs[1] && bufs[2];
        if (!ok)
            buf_bytes = 0;
        if (ok) {
            api.writeBuffer(color, 0, bytes, in.color.data());
            if (has_albedo)
                api.writeBuffer(albedo, 0, bytes, in.albedo.data());
            if (has_normal)
                api.writeBuffer(normal, 0, bytes, in.normal.data());
            ok = check(error);
        }
        // Cycles' prefilters (denoiser_oidn.cpp): Accurate denoises the
        // guides first; Fast gives them noisy (cleanAux off); None takes
        // them as clean.
        const auto q = in.settings.quality;
        const bool accurate = in.settings.prefilter == DenoiseSettings::Accurate;
        const bool clean = in.settings.prefilter != DenoiseSettings::FastPrefilter;
        if (ok && has_albedo && accurate)
            ok = run({{"albedo", albedo}}, albedo, w, h, false, false, q, error);
        if (ok && has_normal && accurate)
            ok = run({{"normal", normal}}, normal, w, h, false, false, q, error);
        if (ok) {
            if (has_normal)
                ok = run({{"color", color}, {"albedo", albedo}, {"normal", normal}}, result, w, h, true, clean, q, error);
            else if (has_albedo)
                ok = run({{"color", color}, {"albedo", albedo}}, result, w, h, true, clean, q, error);
            else
                ok = run({{"color", color}}, result, w, h, true, false, q, error);
        }
        if (ok) {
            out.resize(size_t(w) * h);
            api.readBuffer(result, 0, bytes, out.data());
            ok = check(error);
        }
        return ok;
    }
};

std::unique_ptr<Denoiser> create_oidn(const std::string& given, std::string* error)
{
    std::string path = find_oidn(given);
    if (path.empty()) {
        set_error(error, "oidn: no libOpenImageDenoise.dylib found (pass oidn:/path, set PARHELION_OIDN, or install "
                         "Blender or Homebrew's open-image-denoise)");
        return nullptr;
    }
    auto d = std::make_unique<OidnDenoiser>();
    d->path = path;
    if (!d->api.load(path, error))
        return nullptr;
    d->device = d->api.newDevice(kOidnDeviceDefault);
    if (!d->device) {
        set_error(error, "oidn: no device");
        return nullptr;
    }
    d->api.commitDevice(d->device);
    if (!d->check(error))
        return nullptr;
    return d;
}

// --------------------------------------------------------------------------
// Plugins (film/parhelion_denoise.h).

std::vector<float> packed(const std::vector<float3>& v)
{
    std::vector<float> p(v.size() * 3);
    for (size_t i = 0; i < v.size(); i++) {
        p[i * 3 + 0] = v[i].x;
        p[i * 3 + 1] = v[i].y;
        p[i * 3 + 2] = v[i].z;
    }
    return p;
}

class PluginDenoiser final : public Denoiser {
public:
    void* lib = nullptr;
    ParhelionDenoiseFn fn = nullptr;
    std::string path;

    ~PluginDenoiser() override
    {
        if (lib)
            dlclose(lib);
    }
    std::string name() const override { return "plugin (" + path + ")"; }

    bool denoise(const DenoiseImages& in, std::vector<float3>& out, std::string* error) override
    {
        std::vector<float> color = packed(in.color), albedo = packed(in.albedo), normal = packed(in.normal);
        std::vector<float> result(color.size(), 0.0f);
        ParhelionDenoiseImages im{};
        im.abi_version = PARHELION_DENOISE_ABI_VERSION;
        im.width = in.width;
        im.height = in.height;
        im.color = color.data();
        im.albedo = albedo.empty() ? nullptr : albedo.data();
        im.normal = normal.empty() ? nullptr : normal.data();
        im.output = result.data();
        char msg[512] = {};
        if (fn(&im, msg, sizeof(msg)) != 0) {
            msg[sizeof(msg) - 1] = 0;
            set_error(error, path + ": " + (msg[0] ? msg : "failed"));
            return false;
        }
        out.resize(in.color.size());
        for (size_t i = 0; i < out.size(); i++)
            out[i] = float3{result[i * 3], result[i * 3 + 1], result[i * 3 + 2]};
        return true;
    }
};

std::unique_ptr<Denoiser> create_plugin(const std::string& path, std::string* error)
{
    auto d = std::make_unique<PluginDenoiser>();
    d->path = path;
    d->lib = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!d->lib) {
        set_error(error, std::string("plugin: cannot load ") + path + ": " + dlerror());
        return nullptr;
    }
    d->fn = reinterpret_cast<ParhelionDenoiseFn>(dlsym(d->lib, "parhelion_denoise_v1"));
    if (!d->fn) {
        set_error(error, "plugin: " + path + " does not export parhelion_denoise_v1");
        return nullptr;
    }
    return d;
}

// --------------------------------------------------------------------------
// External command on EXR files.

bool write_rgb_exr(const std::string& path, unsigned w, unsigned h, const std::vector<float3>& v, std::string* error)
{
    ExrImage im;
    im.width = w;
    im.height = h;
    const char* names[3] = {"R", "G", "B"};
    for (int c = 0; c < 3; c++) {
        ExrChannel ch{names[c], std::vector<float>(v.size())};
        for (size_t i = 0; i < v.size(); i++)
            ch.data[i] = c == 0 ? v[i].x : c == 1 ? v[i].y : v[i].z;
        im.channels.push_back(std::move(ch));
    }
    return write_exr_channels(path, im, error);
}

std::string shell_quote(const std::string& s)
{
    std::string q = "'";
    for (char c : s)
        q += c == '\'' ? std::string("'\\''") : std::string(1, c);
    return q + "'";
}

class CommandDenoiser final : public Denoiser {
public:
    std::string command;
    std::string name() const override { return "cmd (" + command + ")"; }

    bool denoise(const DenoiseImages& in, std::vector<float3>& out, std::string* error) override
    {
        std::string tmpl = (fs::temp_directory_path() / "parhelion-denoise-XXXXXX").string();
        if (!mkdtemp(tmpl.data())) {
            set_error(error, "cmd: cannot create a temporary directory");
            return false;
        }
        fs::path dir = tmpl;
        struct Cleanup {
            fs::path d;
            ~Cleanup()
            {
                std::error_code ec;
                fs::remove_all(d, ec);
            }
        } cleanup{dir};

        std::string files[4] = {(dir / "color.exr").string(), (dir / "albedo.exr").string(),
                                (dir / "normal.exr").string(), (dir / "output.exr").string()};
        if (!write_rgb_exr(files[0], in.width, in.height, in.color, error))
            return false;
        if (!in.albedo.empty() && !write_rgb_exr(files[1], in.width, in.height, in.albedo, error))
            return false;
        if (!in.normal.empty() && !write_rgb_exr(files[2], in.width, in.height, in.normal, error))
            return false;

        std::string cmd = command;
        const char* keys[4] = {"{color}", "{albedo}", "{normal}", "{output}"};
        for (int k = 0; k < 4; k++) {
            std::string val = (k == 1 && in.albedo.empty()) || (k == 2 && in.normal.empty()) ? std::string("''")
                                                                                             : shell_quote(files[k]);
            for (size_t p; (p = cmd.find(keys[k])) != std::string::npos;)
                cmd.replace(p, std::strlen(keys[k]), val);
        }
        const char* argv[] = {"/bin/sh", "-c", cmd.c_str(), nullptr};
        pid_t pid;
        if (posix_spawn(&pid, "/bin/sh", nullptr, nullptr, const_cast<char* const*>(argv), environ) != 0) {
            set_error(error, "cmd: cannot start /bin/sh");
            return false;
        }
        int status = 0;
        while (waitpid(pid, &status, 0) < 0 && errno == EINTR) {
        }
        if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) {
            set_error(error, "cmd: command failed (" + command + ")");
            return false;
        }
        ImageRGB res;
        if (!read_exr(files[3], res, error))
            return false;
        if (res.width != in.width || res.height != in.height) {
            set_error(error, "cmd: output has the wrong size");
            return false;
        }
        out = std::move(res.pixels);
        return true;
    }
};

} // namespace

std::unique_ptr<Denoiser> create_denoiser(const std::string& spec, std::string* error)
{
    if (spec == "oidn")
        return create_oidn({}, error);
    if (spec.starts_with("oidn:"))
        return create_oidn(spec.substr(5), error);
    if (spec == "metalfx")
        return create_metalfx_denoiser(error);
    if (spec.starts_with("plugin:"))
        return create_plugin(spec.substr(7), error);
    if (spec.starts_with("cmd:")) {
        auto d = std::make_unique<CommandDenoiser>();
        d->command = spec.substr(4);
        return d;
    }
    if (spec.ends_with(".dylib"))
        return create_plugin(spec, error);
    set_error(error, "unknown denoiser '" + spec + "' (oidn[:path], metalfx, plugin:path.dylib, cmd:command)");
    return nullptr;
}

} // namespace parhelion
