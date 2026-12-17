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
        if (hd)
            write(rgb, hd->width, hd->height, samples, target);
    }

    // alpha: one per pixel (Film > Transparent, holdouts), or empty for 1.

    // A frame of w x h (the viewport's reduced-resolution frames, smaller than the file).
    void write(const std::vector<kernel::float3>& rgb, uint32_t w, uint32_t h, uint32_t samples, uint32_t target,
               const std::vector<float>& alpha = {})
    {
        FilmHeader* hd = header();
        if (!hd || rgb.size() != size_t(w) * h || sizeof(FilmHeader) + size_t(w) * h * 16 > size_)
            return;
        hd->width = w;
        hd->height = h;
        float* px = reinterpret_cast<float*>(base_ + sizeof(FilmHeader));
        for (size_t i = 0; i < rgb.size(); i++) {
            px[i * 4 + 0] = rgb[i].x;
            px[i * 4 + 1] = rgb[i].y;
            px[i * 4 + 2] = rgb[i].z;
            px[i * 4 + 3] = alpha.size() == rgb.size() ? alpha[i] : 1.0f;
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

// The viewport's display buffer (Cycles' BlenderDisplayDriver pixel buffer,
// shared with the add-on through a file both map): half4 RGBA frames, rows
// bottom first, written on the GPU (Device::write_display). One page of
// header, then two slots of slot_bytes, each sized for the whole film (as
// Cycles' PBO, so navigation frames need no new buffer); frames alternate
// between them, so a reader copying the newest slot is safe until the
// generation after the next (it checks the generation again after copying).
struct DisplayHeader {
    char magic[8];
    uint32_t version, width, height, samples, target, generation, slot, slot_bytes;
    uint32_t reserved[6];
};
static_assert(sizeof(DisplayHeader) == 64);

class Display {
public:
    static constexpr size_t kPage = 16384;
    ~Display() { close(); }

    // Room for a w x h film (never shrinks: a reader may have it mapped).
    bool ensure(const std::string& path, uint32_t w, uint32_t h, std::string& err)
    {
        const size_t slot = (size_t(w) * h * 8 + kPage - 1) / kPage * kPage;
        if (base_ && slot <= slot_bytes_)
            return true;
        uint32_t generation = base_ ? header()->generation : 0;
        close();
        fd_ = ::open(path.c_str(), O_RDWR | O_CREAT, 0600);
        if (fd_ < 0) {
            err = path + ": " + std::strerror(errno);
            return false;
        }
        struct stat st;
        size_t size = kPage + 2 * slot;
        if (fstat(fd_, &st) == 0 && size_t(st.st_size) > size)
            size = size_t(st.st_size);
        if (ftruncate(fd_, off_t(size)) != 0) {
            err = path + ": " + std::strerror(errno);
            close();
            return false;
        }
        void* p = mmap(nullptr, size, PROT_READ | PROT_WRITE, MAP_SHARED, fd_, 0);
        if (p == MAP_FAILED) {
            err = path + ": " + std::strerror(errno);
            close();
            return false;
        }
        base_ = static_cast<uint8_t*>(p);
        size_ = size;
        slot_bytes_ = (size - kPage) / 2 / kPage * kPage;
        DisplayHeader* hd = header();
        std::memset(hd, 0, sizeof *hd);
        std::memcpy(hd->magic, "PHXDISP", 8);
        hd->version = 1;
        hd->slot_bytes = uint32_t(slot_bytes_);
        hd->generation = generation;
        return true;
    }

    // The slot the next frame goes to.
    void* next_slot() { return base_ ? base_ + kPage + (header()->slot ^ 1u) * slot_bytes_ : nullptr; }
    size_t slot_bytes() const { return slot_bytes_; }

    void publish(uint32_t w, uint32_t h, uint32_t samples, uint32_t target)
    {
        DisplayHeader* hd = header();
        std::atomic_thread_fence(std::memory_order_release);
        hd->width = w;
        hd->height = h;
        hd->samples = samples;
        hd->target = target;
        hd->slot ^= 1u;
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
    DisplayHeader* header() { return reinterpret_cast<DisplayHeader*>(base_); }
    int fd_ = -1;
    uint8_t* base_ = nullptr;
    size_t size_ = 0, slot_bytes_ = 0;
};

// float to half (round to nearest even), for frames converted on the CPU.
static uint16_t to_half(float f)
{
    _Float16 h = static_cast<_Float16>(f);
    uint16_t u;
    std::memcpy(&u, &h, 2);
    return u;
}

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
        display_path_ = film_path_.substr(0, film_path_.size() - std::string(".film").size()) + ".display";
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
        const RenderSettings keep = rs_;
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
        std::vector<std::string> notes;
        o.load_notes = &notes;
        if (!load_cli_scene(o, scene))
            return error_reply("could not load the scene (see the server's log)");
        rs.passes |= alpha_passes(o, scene);
        if (rs.vector_pass && scene.motion_pass) // the Vector pass's data (scene/pack.cpp motion_pass)
            rs.fpasses |= 1u << K_FP_MOTION;
        double read_ms = ms_since(t0);
        PackedScene packed = pack_scene(scene, o.light_tree, o.cycles_distribution);
        double load_ms = ms_since(t0);
        auto t1 = std::chrono::steady_clock::now();
        dev_.set_scene(packed);
        if (keep_view) {
            rs.width = keep.width;
            rs.height = keep.height;
            rs.full_width = keep.full_width;
            rs.full_height = keep.full_height;
            rs.full_x = keep.full_x;
            rs.full_y = keep.full_y;
            rs.seed = rs_.seed;
        } else {
            region_.clear();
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
        w.key("warnings").begin_array();
        for (const std::string& n : notes)
            w.value(n);
        w.end_array();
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
            // A camera record as the export writes (scene/blend_data.h
            // parse_camera_record): the viewport's view, or a camera.
            SceneCamera sc;
            try {
                sc = parse_camera_record(cam);
            } catch (const std::exception& e) {
                return error_reply(e.what());
            }
            cam_ = OrbitCamera::from_xform(sc.xform, cam.has("yfov") ? sc.yfov : cam_.fov_y, bounds_);
            cam_.pano = sc.pano;
            // The view's depth of field (the viewport: a camera view has the
            // camera's, other views none, as Cycles).
            if (cam.has("dof_aperture_size")) {
                rs_.aperture = float(cam["dof_aperture_size"].num(0.0));
                rs_.focus_distance = float(cam["dof_focus_distance"].num(rs_.focus_distance));
                rs_.blades = uint32_t(cam["dof_blades"].num(0.0));
                rs_.blade_rotation = float(cam["dof_rotation"].num(0.0));
                rs_.aperture_ratio = float(cam["dof_ratio"].num(1.0));
            }
        }
        bool resized = false;
        // width, height: the frame; region [x, y, w, h] (frame pixels, rows
        // from the top; null: the whole frame): the part rendered, as
        // Cycles' render border. The film is the region.
        if (req.has("width") || req.has("height") || req.has("region")) {
            uint32_t w = uint32_t(req["width"].num(frame_w())), h = uint32_t(req["height"].num(frame_h()));
            if (w == 0 || h == 0 || w > 16384 || h > 16384)
                return error_reply("bad film size");
            if (req.has("region")) {
                region_.clear();
                if (req["region"].type() == json::Value::Type::Array) {
                    for (const json::Value& v : req["region"].arr())
                        region_.push_back(std::max(0.0, v.num(0.0)));
                    if (region_.size() != 4)
                        return error_reply("region: [x, y, width, height]");
                }
            }
            uint32_t rx = 0, ry = 0, rw = w, rh = h;
            if (!region_.empty()) {
                rx = std::min(uint32_t(region_[0]), w - 1);
                ry = std::min(uint32_t(region_[1]), h - 1);
                rw = std::clamp(uint32_t(region_[2]), 1u, w - rx);
                rh = std::clamp(uint32_t(region_[3]), 1u, h - ry);
            }
            const bool whole = rx == 0 && ry == 0 && rw == w && rh == h;
            resized = rw != rs_.width || rh != rs_.height;
            rs_.width = rw;
            rs_.height = rh;
            rs_.full_width = whole ? 0u : w;
            rs_.full_height = whole ? 0u : h;
            rs_.full_x = whole ? 0u : rx;
            rs_.full_y = whole ? 0u : ry;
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

    uint32_t frame_w() const { return rs_.full_width ? rs_.full_width : rs_.width; }
    uint32_t frame_h() const { return rs_.full_width ? rs_.full_height : rs_.height; }

    void write_film(uint32_t target)
    {
        if (display_mode_) {
            dev_frame_w_ = rs_.width;
            dev_frame_h_ = rs_.height;
            dev_passes_ = rs_.passes;
            show_accum(target, dev_.samples());
            return;
        }
        dev_.read_accum(accum_);
        film_.write(resolve(accum_, rs_.film_exposure), rs_.width, rs_.height, dev_.samples(), target,
                    resolve_alpha(dev_, accum_, rs_.passes));
    }

    // The frame through a denoiser (the scene's --denoiser, or the
    // viewport's), as render_job does; the film and "save" then hold the
    // denoised image, "save" the noisy one too. rs, kc: the image rendered
    // (a navigation frame's is smaller); samples: the film header's count.
    double denoise(uint32_t target, Denoiser& dn, const DenoiseSettings& s, const RenderSettings& rs,
                   const kernel::Camera& kc, uint32_t samples)
    {
        auto t0 = std::chrono::steady_clock::now();
        dev_.read_accum(accum_);
        noisy_ = resolve(accum_, rs_.film_exposure);
        DenoiseImages in = denoise_inputs(dev_, accum_, noisy_, rs, kc, dn.needs_depth());
        apply_denoise_settings(s, in);
        std::string err;
        if (!dn.denoise(in, denoised_, &err))
            throw std::runtime_error("denoiser: " + err);
        // Cycles denoises the colour; the alpha is the noisy one.
        if (display_mode_)
            show_rgb(denoised_, resolve_alpha(dev_, accum_, rs.passes), rs.width, rs.height, samples, target);
        else
            film_.write(denoised_, rs.width, rs.height, samples, target, resolve_alpha(dev_, accum_, rs.passes));
        return ms_since(t0);
    }

    // The viewport's frame into the display buffer (Cycles' update_display:
    // the film converted to half floats on the device, copy_to_display),
    // the device's current frame (a navigation frame's is smaller).
    void show_accum(uint32_t target, uint32_t samples)
    {
        std::string err;
        if (!display_.ensure(display_path_, rs_.width, rs_.height, err))
            throw std::runtime_error(err);
        if (dev_.write_display(display_.next_slot(), display_.slot_bytes(), rs_.film_exposure)) {
            display_.publish(dev_frame_w_, dev_frame_h_, samples, target);
            return;
        }
        dev_.read_accum(accum_);
        show_rgb(resolve(accum_, rs_.film_exposure), resolve_alpha(dev_, accum_, dev_passes_), dev_frame_w_,
                 dev_frame_h_, samples, target);
    }

    // A frame converted on the CPU (denoised, or a device without write_display).
    void show_rgb(const std::vector<kernel::float3>& rgb, const std::vector<float>& alpha, uint32_t w, uint32_t h,
                  uint32_t samples, uint32_t target)
    {
        std::string err;
        if (!display_.ensure(display_path_, rs_.width, rs_.height, err))
            throw std::runtime_error(err);
        if (rgb.size() != size_t(w) * h || size_t(w) * h * 8 > display_.slot_bytes())
            return;
        uint16_t* out = static_cast<uint16_t*>(display_.next_slot());
        auto c = [](float v) { return to_half(std::clamp(v, 0.0f, 65504.0f)); };
        for (uint32_t y = 0; y < h; y++)
            for (uint32_t x = 0; x < w; x++) {
                const size_t i = size_t(y) * w + x;
                uint16_t* o = out + (size_t(h - 1 - y) * w + x) * 4;
                o[0] = c(rgb[i].x);
                o[1] = c(rgb[i].y);
                o[2] = c(rgb[i].z);
                o[3] = c(alpha.size() == rgb.size() ? alpha[i] : 1.0f);
            }
        display_.publish(w, h, samples, target);
    }

    // Cycles' get_num_samples_during_navigation: as many samples as the
    // divider (in film pixels), at most 4.
    static uint32_t navigation_samples(uint32_t d, uint32_t ps, uint32_t n)
    {
        return std::min(std::max(1u, d / ps), std::min(n, 4u));
    }

    // Cycles' update_start_resolution_divider, in window pixels: the
    // divider whose first frame takes about 1/30 s (40% slack) by the last
    // image's first full-size sample, never below 128 pixels on the long
    // axis; before any timing, 8 film pixels.
    uint32_t start_divider(uint32_t ps, uint32_t n)
    {
        const uint32_t max_div = std::max(rs_.width, rs_.height) * ps / 128u;
        if (start_divider_ == 0)
            start_divider_ = std::min(8u * ps, max_div);
        else if (first_sample_ms_ > 0.0) {
            // Cycles times a sample at the window's resolution (x ps^2).
            const double ratio = first_sample_ms_ * ps * ps / 1000.0 / (1.4 / 30.0);
            const uint32_t ns = navigation_samples(uint32_t(std::ceil(ratio)), ps, n);
            start_divider_ = std::min(uint32_t(std::ceil(std::sqrt(ns * ratio))), max_div);
        }
        return std::max(start_divider_, ps);
    }

    // Cycles' guess_display_update_interval_in_seconds (viewport), in ms.
    static double viewport_interval_ms(double render_ms, uint32_t samples)
    {
        if (render_ms < 1000.0)
            return 100.0;
        if (render_ms < 2000.0)
            return 250.0;
        if (render_ms < 4000.0)
            return 500.0;
        if (render_ms < 8000.0 || samples < 32)
            return 1000.0;
        return 2000.0;
    }

    // The power of two nearest n (Cycles' round_num_samples_to_power_of_2).
    static uint32_t round_pow2(uint32_t n)
    {
        uint32_t lo = 1;
        while (lo * 2 <= n)
            lo *= 2;
        return n - lo < lo * 2 - n ? lo : lo * 2;
    }

    std::string render(const json::Value& req, Connection& c, bool& closed)
    {
        if (!loaded_)
            return error_reply("no scene loaded");
        uint32_t n = uint32_t(req["samples"].num(opts_.spp));
        const double progress_ms = req["progress_ms"].num(250.0);
        uint32_t target = dev_.samples() + n;
        auto t0 = std::chrono::steady_clock::now(), last = t0;
        // Samples per dispatch: the CLI's 16 by default, so the image is the
        // CLI's to the bit (accumulating in other groupings rounds
        // differently). A cancel waits for at most one dispatch. With
        // target_ms (Blender's window is open), each command buffer is kept
        // near target_ms by splitting samples (set_dispatch_splits; the
        // device waits for each, as Cycles' Metal queue), since macOS kills
        // a long one while another app waits for the GPU ("GPU Hang Error").
        const double target_ms = req["target_ms"].num(0.0);
        // Samples per dispatch as Cycles' render scheduler
        // (integrator/render_scheduler.cpp): 1 first, then enough for one
        // display update, rounded to a power of two. batch_updates (a final
        // render): updates every 1 s below 32 samples, then 2 s. interactive
        // (the viewport): every 0.1 s in the first second, then 0.25, 0.5, 1
        // and (past 8 s and 32 samples) 2 s, after one reduced-resolution
        // frame (navigation, start_divider).
        const bool interactive = target_ms > 0.0 && req["interactive"].boolean(false);
        // "display" (the add-on's viewport): frames go to the display buffer
        // as half floats (Cycles' display driver), not to the float film.
        display_mode_ = interactive && req["display"].boolean(false);
        const bool batch_updates = target_ms > 0.0 && req["batch_updates"].boolean(false);
        const bool scheduled = interactive || batch_updates;
        const uint32_t ps = std::clamp(uint32_t(req["pixel_size"].num(1.0)), 1u, 64u);
        uint32_t chunk = target_ms > 0.0 ? 1u : std::clamp(uint32_t(req["chunk"].num(16)), 1u, 1024u);
        // One sample of a large scene over a Retina viewport can take a
        // second (San Miguel: 1.5 s at 3280x1860), and while it runs macOS
        // cannot draw any window (white flashes, pink areas): split it into
        // command buffers of about target_ms each; the count carries over
        // between requests, and starts at one per 512k pixels.
        if (target_ms > 0.0 && splits_ == 0)
            splits_ = std::clamp<uint32_t>(rs_.width * rs_.height / (512u * 1024u), 1u, 256u);
        dev_.set_dispatch_splits(target_ms > 0.0 ? splits_ : 1u);

        auto gpu_error = [&](const GpuError& e) {
            // The accumulation lacks samples: start it again, so a retry
            // (the client's) renders a whole image.
            dev_.reset(rs_);
            JsonWriter w;
            w.begin_object().kv("ok", false).kv("error", std::string(e.what()));
            w.kv("gpu_error", true).kv("retryable", e.retryable).end_object();
            return w.str();
        };
        // Requests that came in meanwhile: 1 a cancel, -1 the client is gone.
        auto poll = [&]() -> int {
            int got = 0;
            std::string line;
            for (int r; (r = c.read_line(line, 0)) != 0;) {
                if (r < 0)
                    return -1;
                json::Value q;
                try {
                    q = json::Value::parse(line);
                } catch (const std::exception&) {
                }
                if (q["cmd"].str() == "cancel")
                    got = 1;
                else if (!c.send(error_reply("busy rendering: send cancel first")))
                    return -1;
            }
            return got;
        };
        auto progress = [&]() {
            JsonWriter w;
            w.begin_object().kv("event", "progress").kv("samples", dev_.samples()).kv("of", target);
            w.kv("seconds", ms_since(t0) / 1000.0).end_object();
            return c.send(w.str());
        };

        // Viewport denoising (Cycles' get_denoise_params, !background):
        // "denoise": {"denoiser", "quality", "prefilter", "guides",
        // "start_sample"}; absent: off. A change starts the image again.
        Denoiser* dn = denoiser_.get();
        DenoiseSettings dset = opts_.denoise;
        uint32_t dn_start = 1;
        if (interactive) {
            const json::Value& dq = req["denoise"];
            const std::string spec = dq.type() == json::Value::Type::Object ? dq["denoiser"].str() : "";
            DenoiseSettings s;
            for (const char* k : {"quality", "prefilter", "guides"})
                if (dq.type() == json::Value::Type::Object && dq[k].type() == json::Value::Type::String &&
                    !set_denoise_setting(s, k, dq[k].str()))
                    return error_reply(std::string("denoise: unknown ") + k + " " + dq[k].str());
            if (spec != vp_spec_) {
                vp_denoiser_.reset();
                vp_spec_ = spec;
                if (!spec.empty()) {
                    std::string err;
                    vp_denoiser_ = create_denoiser(spec, &err);
                    if (!vp_denoiser_) {
                        vp_spec_.clear();
                        return error_reply("denoiser: " + err);
                    }
                }
            }
            const uint32_t start = uint32_t(std::max(0.0, dq["start_sample"].num(1.0)));
            const uint32_t want = vp_denoiser_ ? K_PASS_DENOISE | (vp_denoiser_->needs_depth() ? K_PASS_DEPTH : 0u) : 0u;
            const uint32_t have = rs_.passes & (K_PASS_DENOISE | K_PASS_DEPTH);
            const bool changed = want != have || s.quality != vp_set_.quality || s.prefilter != vp_set_.prefilter ||
                                 s.guides != vp_set_.guides || start != vp_start_;
            vp_set_ = s;
            vp_start_ = start;
            if (changed && dev_.samples() > 0) // Cycles resets on a denoising change too
                dev_.reset(rs_);
            if (want != have) {
                rs_.passes = (rs_.passes & ~(K_PASS_DENOISE | K_PASS_DEPTH)) | want;
                dev_.reset(rs_);
            }
            dn = vp_denoiser_.get();
            dset = vp_set_;
            dn_start = std::max(1u, vp_start_);
        }
        // The viewport's adaptive sampling (Cycles' preview_adaptive_*,
        // blender/sync.cpp): "adaptive": {"threshold", "min_samples"}; null:
        // off; absent: the scene's (final render) settings.
        if (interactive && req.has("adaptive")) {
            const json::Value& aq = req["adaptive"];
            const float th = aq.type() == json::Value::Type::Object ? float(aq["threshold"].num(0.0)) : 0.0f;
            const uint32_t mn = aq.type() == json::Value::Type::Object ? uint32_t(aq["min_samples"].num(0.0)) : 0u;
            if (th != rs_.adaptive_threshold || mn != rs_.adaptive_min_samples) {
                rs_.adaptive_threshold = th;
                rs_.adaptive_min_samples = mn;
                dev_.reset(rs_);
            }
        }
        // Sampling Pattern Automatic is Blue-Noise (first) here (blender/sync.cpp).
        if (rs_.interactive != interactive && dev_.samples() == 0) {
            rs_.interactive = interactive;
            dev_.reset(rs_);
        }
        // The viewport's samples are the image's total (Cycles' preview
        // samples): a render resumed after a pause or a cancel with nothing
        // changed continues to it instead of adding as many again.
        if (interactive) {
            n = n > dev_.samples() ? n - dev_.samples() : 0u;
            target = dev_.samples() + n;
        }
        bool cancelled = false, gone = false;
        // The viewport stops between command buffers when a change comes in,
        // as Cycles' render loop (is_cancel_requested between kernel steps),
        // not after a whole batch (a San Miguel sample: 430 ms). The partial
        // sample is dropped (reset), so the image shown stays.
        struct ClearAbort {
            Device& d;
            ~ClearAbort() { d.set_abort_check({}); }
        } clear_abort{dev_};
        if (interactive)
            dev_.set_abort_check([&]() {
                const int p = poll();
                gone = gone || p < 0;
                cancelled = cancelled || p > 0;
                return p != 0;
            });
        auto render_or_abort = [&](const kernel::Camera& cam, uint32_t k) {
            try {
                dev_.render(cam, k);
                return true;
            } catch (const RenderAborted&) {
                dev_.reset(rs_);
                return false;
            }
        };
        // Navigation (Cycles' resolution divider): a fresh viewport image
        // starts with a frame at 1/d of the window's resolution (d counts
        // window pixels; ps of them make one film pixel), then full size.
        if (interactive && n > 0 && dev_.samples() == 0) {
            uint32_t d = start_divider(ps, n);
            while (d > ps && !cancelled) {
                const uint32_t lw = std::max(1u, rs_.width * ps / d), lh = std::max(1u, rs_.height * ps / d);
                RenderSettings lo = rs_;
                lo.width = lw;
                lo.height = lh;
                if (rs_.full_width) { // the region of the reduced frame
                    lo.full_width = std::max(lw, rs_.full_width * ps / d);
                    lo.full_height = std::max(lh, rs_.full_height * ps / d);
                    lo.full_x = std::min(rs_.full_x * ps / d, lo.full_width - lw);
                    lo.full_y = std::min(rs_.full_y * ps / d, lo.full_height - lh);
                }
                dev_.reset(lo);
                // Small enough for one command buffer per step: the full
                // size's splits (one sample at a time) would wait ~150 times.
                dev_.set_dispatch_splits(1);
                if (!render_or_abort(cam_.to_kernel(lo.full_width ? lo.full_width : lw, lo.full_width ? lo.full_height : lh),
                                     navigation_samples(d, ps, n))) {
                    if (gone) {
                        closed = true;
                        return {};
                    }
                    break;
                }
                try {
                    dev_.finish();
                } catch (const GpuError& e) {
                    return gpu_error(e);
                }
                // Cycles denoises navigation frames too (they count as 1 sample).
                if (dn && dn_start <= 1) {
                    try {
                        denoise(target, *dn, dset, lo,
                                cam_.to_kernel(lo.full_width ? lo.full_width : lw, lo.full_width ? lo.full_height : lh), 0);
                    } catch (const std::exception& e) {
                        return error_reply(e.what());
                    }
                } else if (display_mode_) {
                    dev_frame_w_ = lw;
                    dev_frame_h_ = lh;
                    dev_passes_ = lo.passes;
                    show_accum(target, 0);
                } else {
                    dev_.read_accum(accum_);
                    film_.write(resolve(accum_, rs_.film_exposure), lw, lh, 0, target,
                                resolve_alpha(dev_, accum_, lo.passes));
                }
                const int p = poll();
                if (p < 0 || !progress()) {
                    closed = true;
                    return {};
                }
                cancelled = p > 0;
                // Cycles: past 8 window pixels per film pixel, one more at 4.
                d = d > 8 * ps ? 4 * ps : ps;
            }
            dev_.reset(rs_);
            dev_.set_dispatch_splits(splits_);
        }
        // Cycles' Time Limit (render_scheduler.cpp, final renders): batches no
        // longer than the time left; the render ends (finished, denoised)
        // once the limit is reached.
        const double time_limit_ms = std::max(0.0, req["time_limit"].num(0.0)) * 1000.0;
        bool time_limited = false;
        uint32_t done = 0;
        double dispatch_ms = 0.0, avg_ms = 0.0;
        uint32_t avg_n = 0;
        if (scheduled)
            first_sample_ms_ = 0.0;
        while (done < n && !cancelled) {
            auto td = std::chrono::steady_clock::now();
            const uint32_t k = std::min(chunk, n - done);
            if (!render_or_abort(cam_.to_kernel(frame_w(), frame_h()), k)) {
                if (gone) {
                    closed = true;
                    return {};
                }
                break;
            }
            try {
                dev_.finish();
            } catch (const GpuError& e) {
                return gpu_error(e);
            }
            dispatch_ms = ms_since(td);
            done += k;
            if (target_ms > 0.0 && dispatch_ms > 0.0) {
                const double sample_ms = dispatch_ms / k;
                double longest = dev_.last_max_command_buffer_ms();
                if (!(longest > 0.0))
                    longest = sample_ms;
                if (scheduled) {
                    if (first_sample_ms_ == 0.0)
                        first_sample_ms_ = sample_ms; // Cycles' first_render_time_
                    avg_ms += dispatch_ms;
                    avg_n += k;
                    double interval_ms = interactive ? viewport_interval_ms(ms_since(t0), dev_.samples())
                                                     : (dev_.samples() < 32 ? 1000.0 : 2000.0);
                    if (time_limit_ms > 0.0)
                        interval_ms = std::max(1.0, std::min(interval_ms, time_limit_ms - ms_since(t0)));
                    chunk = round_pow2(uint32_t(std::clamp(interval_ms / (avg_ms / avg_n), 1.0, 1024.0)));
                }
                if ((chunk == 1 || scheduled) && (splits_ > 1 || sample_ms > 1.5 * target_ms)) {
                    // Split each sample: no command buffer much over target_ms.
                    // Raised only while it helps: past a point the device
                    // cannot split further (whole bounce iterations).
                    if (longest > 2.0 * target_ms) {
                        if (last_longest_ == 0.0 || longest < 0.9 * last_longest_) {
                            splits_ = uint32_t(std::min(256.0, std::ceil(splits_ * std::min(longest / target_ms, 4.0))));
                            last_longest_ = longest;
                        }
                    } else if (longest < 0.5 * target_ms && (splits_ > 2 || sample_ms < target_ms)) {
                        // (1 stops splitting: only when a whole sample fits)
                        splits_ = std::max(1u, splits_ / 2);
                        last_longest_ = 0.0;
                    }
                    dev_.set_dispatch_splits(splits_);
                } else if (!scheduled) {
                    chunk = uint32_t(std::clamp(chunk * std::clamp(target_ms / dispatch_ms, 0.5, 2.0), 1.0, 64.0));
                }
            }
            const int p = poll();
            if (p < 0) {
                closed = true;
                return {};
            }
            if (p > 0) {
                cancelled = true;
                break;
            }
            if (time_limit_ms > 0.0 && ms_since(t0) >= time_limit_ms && done < n) {
                time_limited = true;
                break;
            }
            // Scheduled renders update the display after every batch, as Cycles.
            // The viewport's denoiser from its start sample (before: the noisy
            // image), skipped as Cycles' work_need_denoise (delayed: past 4 s
            // and 20 samples, under 1 s since the last update).
            const bool delayed = interactive && dn && ms_since(t0) > 4000.0 && dev_.samples() >= 20 &&
                                 ms_since(last) < 1000.0;
            if (done < n && (scheduled || ms_since(last) >= progress_ms) && !delayed) {
                last = std::chrono::steady_clock::now();
                if (interactive && dn && dev_.samples() >= dn_start) {
                    try {
                        denoise(target, *dn, dset, rs_, cam_.to_kernel(frame_w(), frame_h()), dev_.samples());
                    } catch (const std::exception& e) {
                        return error_reply(e.what());
                    }
                } else {
                    write_film(target);
                }
                if (!progress()) {
                    closed = true;
                    return {};
                }
            }
        }
        denoised_.clear();
        noisy_.clear();
        double denoise_ms = 0.0;
        if (dn && !cancelled && dev_.samples() > 0)
            denoise_ms = denoise(target, *dn, dset, rs_, cam_.to_kernel(frame_w(), frame_h()), dev_.samples());
        else if (dev_.samples() > 0)
            write_film(target);
        // (cancelled before a full-size sample: the image shown stays, as the
        // navigation frame or the last one; an empty film is black)
        JsonWriter w;
        if (target_ms > 0.0)
            std::fprintf(stderr, "render: %u samples in %.0f ms, last dispatch %.0f ms (%u per dispatch, splits %u, longest command buffer %.0f ms)\n",
                         done, ms_since(t0), dispatch_ms, chunk, chunk == 1 || scheduled ? splits_ : 1u,
                         dev_.last_max_command_buffer_ms());
        w.begin_object().kv("ok", true).kv("samples", dev_.samples()).kv("seconds", ms_since(t0) / 1000.0);
        w.kv("cancelled", cancelled).kv("dispatch_ms", dispatch_ms).kv("time_limited", time_limited);
        if (dn && !cancelled)
            w.kv("denoiser", dn->name()).kv("denoise_ms", denoise_ms);
        w.end_object();
        return w.str();
    }

    std::string save(const json::Value& req)
    {
        if (!loaded_)
            return error_reply("no scene loaded");
        dev_.read_accum(accum_);
        std::vector<kernel::float3> rgb = denoised_.empty() ? resolve(accum_, rs_.film_exposure) : denoised_;
        if (const std::string& png = req["png"].str(); !png.empty())
            if (!write_png(png, make_view(opts_).apply(rgb, rs_.width, rs_.height), rs_.width, rs_.height))
                return error_reply("could not write " + png);
        if (const std::string& exr = req["exr"].str(); !exr.empty()) {
            std::string err;
            ExrImage img = exr_with_passes(dev_, accum_, rgb, rs_, opts_.render.passes | (rs_.passes & K_PASS_ALPHA),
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
    std::string display_path_; // the viewport's display buffer (render's "display": true)
    Display display_;
    bool display_mode_ = false;
    uint32_t dev_frame_w_ = 0, dev_frame_h_ = 0, dev_passes_ = 0; // the device's frame, for show_accum
    CliOptions opts_;
    RenderSettings rs_;
    OrbitCamera cam_;
    Bounds bounds_;
    bool loaded_ = false;
    BlendMeshCache mesh_cache_;
    std::vector<kernel::float4> accum_;
    std::unique_ptr<Denoiser> denoiser_;
    std::unique_ptr<Denoiser> vp_denoiser_; // the viewport's ("denoise" in render)
    std::string vp_spec_;
    DenoiseSettings vp_set_;
    uint32_t vp_start_ = 1;
    std::vector<double> region_; // "update" region (frame pixels), empty: the whole frame
    double last_longest_ = 0.0; // the longest command buffer at the last change of splits_
    uint32_t splits_ = 0; // command buffers per viewport sample (render's target_ms); 0: not chosen yet
    uint32_t start_divider_ = 0;  // start_divider (Cycles' start_resolution_divider_); 0: not chosen yet
    double first_sample_ms_ = 0.0; // the last image's first full-size sample (Cycles' first_render_time_)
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
    unlink((socket_path + ".display").c_str());
    std::fprintf(stderr, "serve: %s\n", quit ? "quit" : "client gone, exiting");
    return 0;
}

} // namespace parhelion
