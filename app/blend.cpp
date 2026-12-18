#include "subd/subd.h"
#include "app/blend.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <unistd.h>
#include <vector>

#ifndef PARHELION_ADDON_DIR
#define PARHELION_ADDON_DIR "blender/parhelion"
#endif

namespace parhelion {

namespace fs = std::filesystem;

static std::string env_or(const char* name, const std::string& fallback)
{
    const char* v = std::getenv(name);
    return v && *v ? std::string(v) : fallback;
}

// Single-quoted for /bin/sh.
static std::string sh_quote(const std::string& s)
{
    std::string q = "'";
    for (char c : s)
        q += c == '\'' ? std::string("'\\''") : std::string(1, c);
    return q + "'";
}

static std::string path_hash(const std::string& s)
{
    uint64_t h = 1469598103934665603ull; // FNV-1a
    for (unsigned char c : s)
        h = (h ^ c) * 1099511628211ull;
    char buf[17];
    std::snprintf(buf, sizeof buf, "%016llx", (unsigned long long)h);
    return buf;
}

namespace {

// What the reader thread has seen of Blender's output so far.
struct ExportState {
    std::mutex m;
    int percent = 0;
    std::string stage = "starting Blender";
    std::vector<std::string> warnings;
    std::deque<std::string> tail; // last lines, for errors
    std::string manifest;
    std::atomic<bool> done{false};
};

class ProgressBar {
public:
    explicit ProgressBar(bool tty) : tty_(tty), t0_(std::chrono::steady_clock::now()) {}

    void draw(int percent, const std::string& stage)
    {
        double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0_).count();
        if (!tty_) {
            if (stage != last_stage_)
                std::fprintf(stderr, "blend: %s (%d%%)\n", stage.c_str(), percent);
            last_stage_ = stage;
            return;
        }
        static const char* spin[] = {"⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"};
        // Creep towards the next stage while one runs, so long stages still move.
        shown_ = std::max(shown_, double(percent));
        if (stage == last_stage_)
            shown_ = std::min(shown_ + 0.15, double(std::min(percent + 9, 99)));
        last_stage_ = stage;
        const int width = 30;
        int filled = int(shown_ * width / 100.0 + 0.5);
        std::string bar;
        for (int i = 0; i < width; i++)
            bar += i < filled ? "█" : "░";
        std::fprintf(stderr, "\r\033[2K%s %s %3d%%  %-24s %5.1fs", spin[frame_++ % 10], bar.c_str(), int(shown_),
                     stage.c_str(), secs);
        std::fflush(stderr);
    }

    void finish()
    {
        if (tty_) {
            std::fprintf(stderr, "\r\033[2K");
            std::fflush(stderr);
        }
    }

    double seconds() const
    {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0_).count();
    }

private:
    bool tty_;
    std::chrono::steady_clock::time_point t0_;
    std::string last_stage_;
    double shown_ = 0.0;
    unsigned frame_ = 0;
};

} // namespace

bool blend_to_manifest(const std::string& blend, std::string& manifest, bool force, std::string* error)
{
    auto fail = [&](const std::string& msg) {
        if (error)
            *error = msg;
        return false;
    };
    std::error_code ec;
    fs::path src = fs::canonical(blend, ec);
    if (ec)
        return fail(blend + ": " + ec.message());
    fs::path blender = env_or("PARHELION_BLENDER", "/Applications/Blender.app/Contents/MacOS/Blender");
    if (!fs::exists(blender))
        return fail("Blender not found at " + blender.string() + " (set PARHELION_BLENDER)");
    // The add-on's exporter (blender/parhelion/blend_export.py; $PARHELION_ADDON overrides the
    // folder). PARHELION_BLEND_EXPORT=gltf: a development glTF route, its script in
    // $PARHELION_TOOLS, cached apart.
    const bool gltf = env_or("PARHELION_BLEND_EXPORT", "") == "gltf";
    fs::path addon = env_or("PARHELION_ADDON", PARHELION_ADDON_DIR);
    fs::path tools = env_or("PARHELION_TOOLS", "");
    fs::path script = gltf ? tools / "blend_export.py" : addon / "blend_export.py";
    if (!fs::exists(script))
        return fail(script.string() + (gltf ? " not found (set PARHELION_TOOLS)" : " not found (set PARHELION_ADDON)"));
    fs::path cache = env_or("PARHELION_CACHE", env_or("HOME", "/tmp") + "/Library/Caches/parhelion");
    fs::path dir = cache / "blend" / (src.stem().string() + "-" + path_hash(src.string()) + (gltf ? "-gltf" : ""));
    fs::path out = dir / "scene.json";

    // Current when newer than the .blend and every script the export uses.
    bool current = !force && fs::exists(out);
    if (current) {
        auto t = fs::last_write_time(out);
        std::vector<fs::path> inputs = {src, script};
        if (gltf)
            for (const char* f : {"make_reference_scenes.py", "export_scene.py"})
                inputs.push_back(tools / f);
        // The add-on's exporter (blender/parhelion/*.py).
        for (const auto& e : fs::directory_iterator(addon, ec))
            if (e.path().extension() == ".py")
                inputs.push_back(e.path());
        for (const fs::path& p : inputs)
            if (fs::exists(p) && fs::last_write_time(p) > t)
                current = false;
    }
    if (current) {
        std::fprintf(stderr, "blend: using the cached export of %s (%s)\n", src.filename().c_str(), dir.c_str());
        manifest = out.string();
        return true;
    }
    fs::create_directories(dir, ec);
    if (ec)
        return fail(dir.string() + ": " + ec.message());
    fs::remove(out, ec);

    std::string cmd = sh_quote(blender.string()) + " -b --factory-startup --disable-autoexec " +
                      sh_quote(src.string()) + " --python-exit-code 1 --python " + sh_quote(script.string()) +
                      " -- --out " + sh_quote(dir.string()) + (gltf ? " --gltf" : "") + " 2>&1";
    // The exporter dices adaptive subdivision itself without OpenSubdiv here
    // (export.py renderer_features); a value already set wins (tests).
    setenv("PARHELION_OPENSUBDIV", subd::has_opensubdiv() ? "1" : "0", 0);
    FILE* pipe = popen(cmd.c_str(), "r");
    if (!pipe)
        return fail("could not run Blender");

    ExportState st;
    fs::path log_path = dir / "export.log";
    std::thread reader([&] {
        std::ofstream log(log_path);
        char buf[4096];
        while (std::fgets(buf, sizeof buf, pipe)) {
            std::string line = buf;
            if (!line.empty() && line.back() == '\n')
                line.pop_back();
            log << line << '\n';
            std::lock_guard<std::mutex> lock(st.m);
            st.tail.push_back(line);
            if (st.tail.size() > 25)
                st.tail.pop_front();
            if (line.starts_with("@@PROGRESS ")) {
                size_t sp = line.find(' ', 11);
                st.percent = std::atoi(line.c_str() + 11);
                st.stage = sp == std::string::npos ? "" : line.substr(sp + 1);
            } else if (line.starts_with("@@WARN ")) {
                st.warnings.push_back(line.substr(7));
            } else if (constexpr std::string_view tag = "@@PARHELION_MANIFEST "; line.starts_with(tag)) {
                st.manifest = line.substr(tag.size());
            } else if (line.starts_with("Read blend:") || line.starts_with("Blender ")) {
                if (st.percent < 5) {
                    st.percent = 5;
                    st.stage = "opening the .blend";
                }
            }
        }
        st.done = true;
    });

    ProgressBar bar(isatty(STDERR_FILENO) != 0);
    std::fprintf(stderr, "blend: exporting %s with Blender\n", src.filename().c_str());
    while (!st.done) {
        {
            std::lock_guard<std::mutex> lock(st.m);
            bar.draw(st.percent, st.stage);
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(80));
    }
    reader.join();
    int status = pclose(pipe);
    bar.finish();

    if (status != 0 || st.manifest.empty() || !fs::exists(st.manifest)) {
        std::string msg = "Blender could not export " + src.string() + " (log: " + log_path.string() + "):";
        for (const std::string& l : st.tail)
            msg += "\n  " + l;
        return fail(msg);
    }
    for (const std::string& w : st.warnings)
        std::fprintf(stderr, "blend: warning: %s\n", w.c_str());
    std::fprintf(stderr, "blend: exported in %.1f s (%s)\n", bar.seconds(), dir.c_str());
    manifest = st.manifest;
    return true;
}

} // namespace parhelion
