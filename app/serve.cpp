#include "app/serve.h"

#include "app/cli.h"
#include "app/json_writer.h"
#include "app/render_output.h"
#include "device/metal/metal_device.h"
#include "film/denoise.h"
#include "kernel/passes.h"
#include "film/exr.h"
#include "film/image_io.h"
#include "scene/blend_data.h"
#include "scene/json.h"
#include "scene/pack.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <sys/stat.h>
#include <memory>
#include <stdexcept>
#include <poll.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>

namespace parhelion {

namespace {

constexpr int kVersion = 1;

double ms_since(std::chrono::steady_clock::time_point t0)
{
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

struct FilmHeader {
    char magic[8];
    uint32_t version, width, height, channels, samples, target, generation;
    uint32_t reserved[7];
};
static_assert(sizeof(FilmHeader) == 64);

// The shared-memory film: a file both processes map.
class Film {
public:
    ~Film() { close(); }

    bool open(const std::string& path, uint32_t w, uint32_t h, std::string& err)
    {
        uint32_t generation = header() ? header()->generation : 0;
        close();
        fd_ = ::open(path.c_str(), O_RDWR | O_CREAT, 0600);
        if (fd_ < 0) {
            err = path + ": " + std::strerror(errno);
            return false;
        }
        size_ = sizeof(FilmHeader) + size_t(w) * h * 16;
        // Never shrinks: a client may have the larger file mapped (the viewport reads it
        // while the film is resized), and reading past a shrunk file's end is SIGBUS.
        struct stat st;
        if (fstat(fd_, &st) == 0 && size_t(st.st_size) > size_)
            size_ = size_t(st.st_size);
        if (ftruncate(fd_, off_t(size_)) != 0) {
            err = path + ": " + std::strerror(errno);
            close();
            return false;
        }
        void* p = mmap(nullptr, size_, PROT_READ | PROT_WRITE, MAP_SHARED, fd_, 0);
        if (p == MAP_FAILED) {
            err = path + ": " + std::strerror(errno);
            close();
            return false;
        }
        base_ = static_cast<uint8_t*>(p);
        FilmHeader* hd = header();
        std::memset(hd, 0, sizeof *hd);
        std::memcpy(hd->magic, "PHXFILM", 8);
        hd->version = 1;
        hd->width = w;
        hd->height = h;
        hd->channels = 4;
        hd->generation = generation + 1;
        return true;
    }

    void write(const std::vector<kernel::float3>& rgb, uint32_t samples, uint32_t target)
    {
        FilmHeader* hd = header();
        if (!hd || rgb.size() != size_t(hd->width) * hd->height)
            return;
        float* px = reinterpret_cast<float*>(base_ + sizeof(FilmHeader));
        for (size_t i = 0; i < rgb.size(); i++) {
            px[i * 4 + 0] = rgb[i].x;
            px[i * 4 + 1] = rgb[i].y;
            px[i * 4 + 2] = rgb[i].z;
            px[i * 4 + 3] = 1.0f;
        }
        hd->samples = samples;
        hd->target = target;
        std::atomic_thread_fence(std::memory_order_release);
        hd->generation++;
    }

    void close()
    {
        if (base_)
            munmap(base_, size_);
        if (fd_ >= 0)
            ::close(fd_);
        base_ = nullptr;
        fd_ = -1;
    }

private:
    FilmHeader* header() { return base_ ? reinterpret_cast<FilmHeader*>(base_) : nullptr; }
    int fd_ = -1;
    uint8_t* base_ = nullptr;
    size_t size_ = 0;
};

// Lines in and out of the client's socket.
class Connection {
public:
    explicit Connection(int fd) : fd_(fd) {}
    ~Connection() { ::close(fd_); }

    // 1: a line; 0: none within timeout_ms (-1 waits); -1: closed.
    int read_line(std::string& line, int timeout_ms)
    {
        for (;;) {
            size_t nl = buf_.find('\n');
            if (nl != std::string::npos) {
                line = buf_.substr(0, nl);
                buf_.erase(0, nl + 1);
                return 1;
            }
            if (closed_)
                return -1;
            pollfd p{fd_, POLLIN, 0};
            int r = poll(&p, 1, timeout_ms);
            if (r < 0 && errno == EINTR)
                continue;
            if (r == 0)
                return 0;
            char tmp[65536];
            ssize_t n = recv(fd_, tmp, sizeof tmp, 0);
            if (n < 0 && errno == EINTR)
                continue;
            if (n <= 0) {
                closed_ = true;
                return -1;
            }
            buf_.append(tmp, size_t(n));
        }
    }

    bool send(const std::string& s)
    {
        std::string out = s + "\n";
        size_t off = 0;
        while (off < out.size()) {
            ssize_t n = ::send(fd_, out.data() + off, out.size() - off, 0);
            if (n < 0 && errno == EINTR)
                continue;
            if (n <= 0) {
                closed_ = true;
                return false;
            }
            off += size_t(n);
        }
        return true;
    }

private:
    int fd_;
    std::string buf_;
    bool closed_ = false;
};

std::string error_reply(const std::string& msg)
{
    JsonWriter w;
    w.begin_object().kv("ok", false).kv("error", msg).end_object();
    return w.str();
}

class Server {
public:
    Server(Device& dev, MetalDevice* mdev, std::string film_path)
        : dev_(dev), mdev_(mdev), film_path_(std::move(film_path))
    {
        if (mdev_) // "edit" rebuilds only the meshes that changed
            mdev_->keep_mesh_structures(true);
    }

    // Handles requests until "quit" (true) or the client goes away (false).
    bool run(Connection& c)
    {
        std::string line;
        for (;;) {
            int r = c.read_line(line, -1);
            if (r < 0)
                return false;
            json::Value req;
            try {
                req = json::Value::parse(line);
            } catch (const std::exception& e) {
                if (!c.send(error_reply(std::string("bad request: ") + e.what())))
                    return false;
                continue;
            }
            const std::string& cmd = req["cmd"].str();
            std::string reply;
            bool quit = false;
            try {
                if (cmd == "ping") {
                    JsonWriter w;
                    w.begin_object().kv("ok", true).kv("version", kVersion).end_object();
                    reply = w.str();
                } else if (cmd == "load") {
                    reply = load(req, false);
                } else if (cmd == "edit") {
                    reply = load(req, true);
                } else if (cmd == "update") {
                    reply = update(req);
                } else if (cmd == "render") {
                    bool closed = false;
                    reply = render(req, c, closed);
                    if (closed)
                        return false;
                } else if (cmd == "save") {
                    reply = save(req);
                } else if (cmd == "cancel") {
                    continue; // nothing is rendering: a late cancel
                } else if (cmd == "quit") {
                    reply = R"({"ok": true})";
                    quit = true;
                } else {
                    reply = error_reply("unknown command '" + cmd + "'");
                }
            } catch (const std::exception& e) {
                reply = error_reply(e.what());
            }
            if (!c.send(reply))
                return false;
            if (quit)
                return true;
        }
    }

private:
    // "load", or with keep_view "edit": the scene again, as edited, keeping the
    // camera and the film size (the viewport's), and reusing the meshes whose
    // files did not change (BlendMeshCache) and their acceleration structures.
    std::string load(const json::Value& req, bool keep_view)
    {
        if (keep_view && !loaded_)
            return error_reply("no scene loaded");
        auto t0 = std::chrono::steady_clock::now();
        std::vector<std::string> args = {"parhelion"};
        for (const json::Value& a : req["args"].arr())
            args.push_back(a.str());
        std::vector<char*> av;
        for (std::string& s : args)
            av.push_back(s.data());
        CliOptions o;
        if (!parse_cli(int(av.size()), av.data(), o))
            return error_reply("bad scene options");
        if (!o.rest.empty())
            return error_reply("unknown option " + o.rest[0]);
        const uint32_t keep_w = rs_.width, keep_h = rs_.height;
        o.blend_mesh_cache = &mesh_cache_;
        loaded_ = false;
        denoiser_.reset();
        denoised_.clear();
        noisy_.clear();
        RenderSettings rs = o.render;
        if (!o.denoiser.empty()) { // as render_job: the denoiser adds passes
            std::string err;
            denoiser_ = create_denoiser(o.denoiser, &err);
            if (!denoiser_)
                return error_reply("denoiser: " + err);
            rs.passes |= K_PASS_DENOISE | (denoiser_->needs_depth() ? K_PASS_DEPTH : 0u);
        }
        Scene scene;
        if (!load_cli_scene(o, scene))
            return error_reply("could not load the scene (see the server's log)");
        double read_ms = ms_since(t0);
        PackedScene packed = pack_scene(scene, o.light_tree);
        double load_ms = ms_since(t0);
        auto t1 = std::chrono::steady_clock::now();
        dev_.set_scene(packed);
        if (keep_view) {
            rs.width = keep_w;
            rs.height = keep_h;
            rs.seed = rs_.seed;
        }
        rs_ = rs;
        dev_.reset(rs_);
        if (mdev_)
            mdev_->wait_for_kernels();
        double upload_ms = ms_since(t1);
        bounds_ = scene.world_bounds();
        if (!keep_view) // "edit": the camera stays where the client put it
            cam_ = OrbitCamera::for_scene(scene);
        opts_ = std::move(o);
        opts_.blend_mesh_cache = nullptr;
        std::string err;
        if (!film_.open(film_path_, rs_.width, rs_.height, err))
            return error_reply(err);
        loaded_ = true;
        std::fprintf(stderr, "serve: loaded %zu triangles, %zu instances (%.0f ms, upload %.0f ms)\n",
                     scene.triangle_count(), scene.instances.size(), load_ms, upload_ms);
        JsonWriter w;
        w.begin_object().kv("ok", true).kv("width", rs_.width).kv("height", rs_.height).kv("spp", opts_.spp);
        w.kv("film", film_path_).kv("triangles", scene.triangle_count()).kv("instances", scene.instances.size());
        w.kv("load_ms", load_ms).kv("read_ms", read_ms).kv("upload_ms", upload_ms);
        w.kv("meshes_cached", mesh_cache_.hits).kv("meshes_read", mesh_cache_.misses);
        if (mdev_)
            w.kv("structures_reused", mdev_->info().meshes_reused).kv("structures_built", mdev_->info().meshes_rebuilt);
        w.end_object();
        return w.str();
    }

    std::string update(const json::Value& req)
    {
        if (!loaded_)
            return error_reply("no scene loaded");
        if (const json::Value& cam = req["camera"]; cam.is_object()) {
            const json::Value& mv = cam["matrix"];
            if (!mv.is_array() || mv.size() != 16)
                return error_reply("camera needs a 16-number matrix");
            simd_float4x4 mb;
            for (int r = 0; r < 4; r++)
                for (int c = 0; c < 4; c++)
                    mb.columns[c][r] = float(mv[size_t(r * 4 + c)].num());
            // Blender axes to PARHELION's, the camera keeping its own axes
            // (scene/blend_data.cpp).
            simd_float4x4 C = simd_matrix(simd_make_float4(1, 0, 0, 0), simd_make_float4(0, 0, -1, 0),
                                          simd_make_float4(0, 1, 0, 0), simd_make_float4(0, 0, 0, 1));
            cam_ = OrbitCamera::from_xform(simd_mul(C, mb), float(cam["yfov"].num(cam_.fov_y)), bounds_);
        }
        bool resized = false;
        if (req.has("width") || req.has("height")) {
            uint32_t w = uint32_t(req["width"].num(rs_.width)), h = uint32_t(req["height"].num(rs_.height));
            if (w == 0 || h == 0 || w > 16384 || h > 16384)
                return error_reply("bad film size");
            resized = w != rs_.width || h != rs_.height;
            rs_.width = w;
            rs_.height = h;
        }
        if (req.has("seed"))
            rs_.seed = uint32_t(req["seed"].num());
        dev_.reset(rs_);
        denoised_.clear();
        noisy_.clear();
        if (resized) {
            std::string err;
            if (!film_.open(film_path_, rs_.width, rs_.height, err))
                return error_reply(err);
        }
        JsonWriter w;
        w.begin_object().kv("ok", true).kv("width", rs_.width).kv("height", rs_.height).kv("film", film_path_);
        w.end_object();
        return w.str();
    }

    void write_film(uint32_t target)
    {
        dev_.read_accum(accum_);
        film_.write(resolve(accum_), dev_.samples(), target);
    }

    // The finished frame through the scene's denoiser (--denoiser), as render_job does; the
    // film and "save" then hold the denoised image, "save" the noisy one too.
    double denoise(uint32_t target)
    {
        auto t0 = std::chrono::steady_clock::now();
        dev_.read_accum(accum_);
        noisy_ = resolve(accum_);
        DenoiseImages in = denoise_inputs(dev_, accum_, noisy_, rs_, cam_.to_kernel(rs_.width, rs_.height),
                                          denoiser_->needs_depth());
        std::string err;
        if (!denoiser_->denoise(in, denoised_, &err))
            throw std::runtime_error("denoiser: " + err);
        film_.write(denoised_, dev_.samples(), target);
        return ms_since(t0);
    }

    std::string render(const json::Value& req, Connection& c, bool& closed)
    {
        if (!loaded_)
            return error_reply("no scene loaded");
        const uint32_t n = uint32_t(req["samples"].num(opts_.spp));
        const double progress_ms = req["progress_ms"].num(250.0);
        const uint32_t target = dev_.samples() + n;
        auto t0 = std::chrono::steady_clock::now(), last = t0;
        // Samples per dispatch: the CLI's 16 by default, so the image is the
        // CLI's to the bit (accumulating in other groupings rounds
        // differently). A cancel waits for at most one dispatch. With
        // target_ms (the viewport), the count adapts so each dispatch takes
        // about that long, starting at 1 as the viewer does: one command
        // buffer of many samples over a large film can run for seconds, and
        // macOS kills it ("GPU Hang Error") when another app (Blender's own
        // drawing) is waiting for the GPU.
        const double target_ms = req["target_ms"].num(0.0);
        uint32_t chunk = target_ms > 0.0 ? 1u : std::clamp(uint32_t(req["chunk"].num(16)), 1u, 1024u);
        uint32_t done = 0;
        double dispatch_ms = 0.0;
        bool cancelled = false;
        while (done < n) {
            auto td = std::chrono::steady_clock::now();
            uint32_t k = std::min(chunk, n - done);
            dev_.render(cam_.to_kernel(rs_.width, rs_.height), k);
            try {
                dev_.finish();
            } catch (const GpuError& e) {
                // The accumulation lacks samples: start it again, so a retry
                // (the client's) renders a whole image.
                dev_.reset(rs_);
                JsonWriter w;
                w.begin_object().kv("ok", false).kv("error", std::string(e.what()));
                w.kv("gpu_error", true).kv("retryable", e.retryable).end_object();
                return w.str();
            }
            dispatch_ms = ms_since(td);
            done += k;
            if (target_ms > 0.0 && dispatch_ms > 0.0)
                chunk = uint32_t(std::clamp(chunk * std::clamp(target_ms / dispatch_ms, 0.5, 2.0), 1.0, 64.0));
            std::string line;
            for (int r; (r = c.read_line(line, 0)) != 0;) {
                if (r < 0) {
                    closed = true;
                    return {};
                }
                json::Value q;
                try {
                    q = json::Value::parse(line);
                } catch (const std::exception&) {
                }
                if (q["cmd"].str() == "cancel")
                    cancelled = true;
                else if (!c.send(error_reply("busy rendering: send cancel first"))) {
                    closed = true;
                    return {};
                }
            }
            if (cancelled)
                break;
            if (done < n && ms_since(last) >= progress_ms) {
                last = std::chrono::steady_clock::now();
                write_film(target);
                JsonWriter w;
                w.begin_object().kv("event", "progress").kv("samples", dev_.samples()).kv("of", target);
                w.kv("seconds", ms_since(t0) / 1000.0).end_object();
                if (!c.send(w.str())) {
                    closed = true;
                    return {};
                }
            }
        }
        denoised_.clear();
        noisy_.clear();
        double denoise_ms = 0.0;
        if (denoiser_ && !cancelled)
            denoise_ms = denoise(target);
        else
            write_film(target);
        JsonWriter w;
        w.begin_object().kv("ok", true).kv("samples", dev_.samples()).kv("seconds", ms_since(t0) / 1000.0);
        w.kv("cancelled", cancelled).kv("dispatch_ms", dispatch_ms);
        if (denoiser_ && !cancelled)
            w.kv("denoiser", denoiser_->name()).kv("denoise_ms", denoise_ms);
        w.end_object();
        return w.str();
    }

    std::string save(const json::Value& req)
    {
        if (!loaded_)
            return error_reply("no scene loaded");
        dev_.read_accum(accum_);
        std::vector<kernel::float3> rgb = denoised_.empty() ? resolve(accum_) : denoised_;
        if (const std::string& png = req["png"].str(); !png.empty())
            if (!write_png(png, make_view(opts_).apply(rgb, rs_.width, rs_.height), rs_.width, rs_.height))
                return error_reply("could not write " + png);
        if (const std::string& exr = req["exr"].str(); !exr.empty()) {
            std::string err;
            ExrImage img = exr_with_passes(dev_, accum_, rgb, rs_, opts_.render.passes,
                                           denoised_.empty() ? nullptr : &noisy_);
            if (!write_exr_channels(exr, img, &err))
                return error_reply(err);
        }
        return R"({"ok": true})";
    }

    Device& dev_;
    MetalDevice* mdev_;
    std::string film_path_;
    Film film_;
    CliOptions opts_;
    RenderSettings rs_;
    OrbitCamera cam_;
    Bounds bounds_;
    bool loaded_ = false;
    BlendMeshCache mesh_cache_;
    std::vector<kernel::float4> accum_;
    std::unique_ptr<Denoiser> denoiser_;
    std::vector<kernel::float3> denoised_, noisy_; // after a denoised render

};

} // namespace

int serve_main(const std::string& socket_path, Device& dev, MetalDevice* mdev)
{
    std::signal(SIGPIPE, SIG_IGN);
    sockaddr_un addr{};
    addr.sun_family = AF_UNIX;
    if (socket_path.size() >= sizeof addr.sun_path) {
        std::fprintf(stderr, "serve: socket path too long (%zu bytes, at most %zu)\n", socket_path.size(),
                     sizeof addr.sun_path - 1);
        return 2;
    }
    std::memcpy(addr.sun_path, socket_path.c_str(), socket_path.size() + 1);
    int ls = socket(AF_UNIX, SOCK_STREAM, 0);
    if (ls < 0) {
        std::perror("serve: socket");
        return 1;
    }
    unlink(socket_path.c_str());
    if (bind(ls, reinterpret_cast<sockaddr*>(&addr), sizeof addr) != 0 || listen(ls, 1) != 0) {
        std::fprintf(stderr, "serve: %s: %s\n", socket_path.c_str(), std::strerror(errno));
        close(ls);
        return 1;
    }
    std::fprintf(stderr, "serve: listening on %s (%s)\n", socket_path.c_str(), dev.name().c_str());
    int fd;
    while ((fd = accept(ls, nullptr, nullptr)) < 0 && errno == EINTR) {
    }
    close(ls);
    unlink(socket_path.c_str());
    if (fd < 0) {
        std::perror("serve: accept");
        return 1;
    }
    int one = 1;
    setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof one);
    bool quit;
    {
        Connection c(fd);
        Server s(dev, mdev, socket_path + ".film");
        quit = s.run(c);
    }
    unlink((socket_path + ".film").c_str());
    std::fprintf(stderr, "serve: %s\n", quit ? "quit" : "client gone, exiting");
    return 0;
}

} // namespace parhelion
