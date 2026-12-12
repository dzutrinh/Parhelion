#include "film/exr.h"

#include <algorithm>

#include <zlib.h>

#include <cstdint>
#include <cstring>
#include <fstream>
#include <iterator>
#include <map>

namespace parhelion {

namespace {

enum Compression : uint8_t { kNone = 0, kRle = 1, kZips = 2, kZip = 3, kPiz = 4, kPxr24 = 5,
                             kB44 = 6, kB44a = 7, kDwaa = 8, kDwab = 9 };

const char* compression_name(uint8_t c)
{
    static const char* names[] = {"NONE", "RLE", "ZIPS", "ZIP", "PIZ", "PXR24", "B44", "B44A", "DWAA", "DWAB"};
    return c < 10 ? names[c] : "unknown";
}

int lines_per_block(uint8_t c)
{
    switch (c) {
    case kNone: case kRle: case kZips: return 1;
    case kZip: case kPxr24: return 16;
    case kPiz: case kB44: case kB44a: case kDwaa: return 32;
    case kDwab: return 256;
    default: return 0;
    }
}

float half_to_float(uint16_t h)
{
    uint32_t sign = uint32_t(h & 0x8000) << 16;
    uint32_t exp = (h >> 10) & 0x1f;
    uint32_t mant = h & 0x3ff;
    uint32_t bits;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else { // subnormal: normalise
            exp = 127 - 15 + 1;
            while ((mant & 0x400) == 0) {
                mant <<= 1;
                exp--;
            }
            mant &= 0x3ff;
            bits = sign | (exp << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7f800000 | (mant << 13);
    } else {
        bits = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

template <typename T>
T rd(const uint8_t* p)
{
    T v;
    std::memcpy(&v, p, sizeof(T)); // EXR is little-endian, as is Apple Silicon
    return v;
}

bool fail(std::string* error, const std::string& msg)
{
    if (error)
        *error = msg;
    return false;
}

// ZIP blocks: zlib, then the byte predictor, then two interleaved halves.
bool unzip_block(const uint8_t* src, size_t src_size, std::vector<uint8_t>& out, size_t raw_size)
{
    std::vector<uint8_t> tmp(raw_size);
    uLongf len = uLongf(raw_size);
    if (uncompress(tmp.data(), &len, src, uLong(src_size)) != Z_OK || len != raw_size)
        return false;
    for (size_t i = 1; i < raw_size; i++)
        tmp[i] = uint8_t(tmp[i - 1] + tmp[i] - 128);
    out.resize(raw_size);
    const uint8_t* t1 = tmp.data();
    const uint8_t* t2 = tmp.data() + (raw_size + 1) / 2;
    for (size_t i = 0; i < raw_size; i++)
        out[i] = (i & 1) ? *t2++ : *t1++;
    return true;
}

void zip_block(const std::vector<uint8_t>& raw, std::vector<uint8_t>& out)
{
    size_t n = raw.size();
    std::vector<uint8_t> tmp(n);
    size_t half = (n + 1) / 2;
    for (size_t i = 0; i < n; i++)
        tmp[(i & 1) ? half + i / 2 : i / 2] = raw[i];
    uint8_t prev = tmp[0];
    for (size_t i = 1; i < n; i++) {
        uint8_t cur = tmp[i];
        tmp[i] = uint8_t(cur - prev + 128);
        prev = cur;
    }
    uLongf len = compressBound(uLong(n));
    out.resize(len);
    compress2(out.data(), &len, tmp.data(), uLong(n), Z_DEFAULT_COMPRESSION);
    out.resize(len);
}

struct Channel {
    std::string name;
    int type; // 0 uint, 1 half, 2 float
};

} // namespace

bool read_exr_channels(const std::string& path, ExrImage& out, std::string* error)
{
    std::ifstream f(path, std::ios::binary);
    if (!f)
        return fail(error, "cannot open " + path);
    std::vector<uint8_t> d((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    if (d.size() < 8 || rd<uint32_t>(d.data()) != 20000630u)
        return fail(error, path + ": not an OpenEXR file");
    uint32_t version = rd<uint32_t>(d.data() + 4);
    if ((version & 0xff) != 2)
        return fail(error, path + ": unsupported EXR version");
    if (version & 0x200)
        return fail(error, path + ": tiled EXR is not supported");
    if (version & 0x800)
        return fail(error, path + ": deep EXR is not supported");
    const bool multipart = (version & 0x1000) != 0;

    // Headers: one, or (multi-part) a list ended by an empty header.
    struct Part {
        std::vector<Channel> channels;
        uint8_t compression = 255;
        int32_t x0 = 0, y0 = 0, x1 = -1, y1 = -1;
        std::string type = "scanlineimage";
        int32_t chunks = -1;
        size_t first_channel = 0; // index into out.channels
    };
    std::vector<Part> parts;
    size_t p = 8;
    auto read_str = [&](std::string& s) {
        size_t e = p;
        while (e < d.size() && d[e] != 0)
            e++;
        if (e >= d.size())
            return false;
        s.assign(reinterpret_cast<const char*>(&d[p]), e - p);
        p = e + 1;
        return true;
    };
    for (;;) {
        if (p >= d.size())
            return fail(error, path + ": truncated header");
        if (multipart && d[p] == 0) { // empty header: end of the list
            p++;
            break;
        }
        Part part;
        for (;;) {
            if (p >= d.size())
                return fail(error, path + ": truncated header");
            if (d[p] == 0) {
                p++;
                break;
            }
            std::string name, type;
            if (!read_str(name) || !read_str(type) || p + 4 > d.size())
                return fail(error, path + ": bad header");
            uint32_t size = rd<uint32_t>(&d[p]);
            p += 4;
            if (p + size > d.size())
                return fail(error, path + ": bad header");
            const uint8_t* v = &d[p];
            if (name == "channels") {
                size_t q = 0;
                while (q < size && v[q] != 0) {
                    size_t e = q;
                    while (e < size && v[e] != 0)
                        e++;
                    Channel c;
                    c.name.assign(reinterpret_cast<const char*>(v + q), e - q);
                    c.type = rd<int32_t>(v + e + 1);
                    int32_t xs = rd<int32_t>(v + e + 9), ys = rd<int32_t>(v + e + 13);
                    if (xs != 1 || ys != 1)
                        return fail(error, path + ": subsampled channels are not supported");
                    part.channels.push_back(c);
                    q = e + 17;
                }
            } else if (name == "compression") {
                part.compression = v[0];
            } else if (name == "dataWindow") {
                part.x0 = rd<int32_t>(v);
                part.y0 = rd<int32_t>(v + 4);
                part.x1 = rd<int32_t>(v + 8);
                part.y1 = rd<int32_t>(v + 12);
            } else if (name == "type") {
                part.type.assign(reinterpret_cast<const char*>(v), size > 0 && v[size - 1] == 0 ? size - 1 : size);
            } else if (name == "chunkCount") {
                part.chunks = rd<int32_t>(v);
            }
            p += size;
        }
        parts.push_back(part);
        if (!multipart)
            break;
    }
    if (parts.empty())
        return fail(error, path + ": no image parts");

    const Part& first = parts[0];
    if (first.x1 < first.x0 || first.y1 < first.y0)
        return fail(error, path + ": empty image");
    unsigned w = unsigned(first.x1 - first.x0 + 1), h = unsigned(first.y1 - first.y0 + 1);
    out.width = w;
    out.height = h;
    out.channels.clear();
    for (Part& part : parts) {
        if (part.type != "scanlineimage")
            return fail(error, path + ": part type " + part.type + " is not supported");
        if (part.compression != kNone && part.compression != kZips && part.compression != kZip)
            return fail(error, path + ": " + compression_name(part.compression) +
                                   " compression is not supported (use NONE, ZIPS or ZIP)");
        if (part.x0 != first.x0 || part.y0 != first.y0 || part.x1 != first.x1 || part.y1 != first.y1)
            return fail(error, path + ": parts with different data windows are not supported");
        part.first_channel = out.channels.size();
        for (const Channel& c : part.channels)
            out.channels.push_back({c.name, std::vector<float>(size_t(w) * h, 0.0f)});
    }
    if (out.channels.empty())
        return fail(error, path + ": no channels");

    // Offset tables, one per part, then the chunks (multi-part chunks start
    // with their part number).
    std::vector<uint8_t> block;
    for (const Part& part : parts) {
        int lpb = lines_per_block(part.compression);
        unsigned blocks = part.chunks >= 0 ? unsigned(part.chunks) : (h + lpb - 1) / lpb;
        size_t pixel_bytes = 0;
        for (const Channel& c : part.channels)
            pixel_bytes += c.type == 1 ? 2 : 4;
        if (p + 8 * size_t(blocks) > d.size())
            return fail(error, path + ": truncated offset table");
        size_t table = p;
        p += 8 * size_t(blocks);
        for (unsigned b = 0; b < blocks; b++) {
            uint64_t off = rd<uint64_t>(&d[table + 8 * b]);
            if (multipart)
                off += 4;
            if (off + 8 > d.size())
                return fail(error, path + ": bad block offset");
            int32_t by = rd<int32_t>(&d[off]);
            uint32_t packed = rd<uint32_t>(&d[off + 4]);
            if (off + 8 + packed > d.size())
                return fail(error, path + ": truncated block");
            unsigned line0 = unsigned(by - part.y0);
            if (line0 >= h)
                return fail(error, path + ": bad block line");
            unsigned lines = std::min<unsigned>(lpb, h - line0);
            size_t raw = size_t(w) * pixel_bytes * lines;
            const uint8_t* src = &d[off + 8];
            if (packed < raw) {
                if (!unzip_block(src, packed, block, raw))
                    return fail(error, path + ": corrupt ZIP block");
            } else {
                block.assign(src, src + raw);
            }
            // Per scanline: each channel's run of w values, in header order.
            const uint8_t* q = block.data();
            for (unsigned l = 0; l < lines; l++) {
                for (size_t c = 0; c < part.channels.size(); c++) {
                    int t = part.channels[c].type;
                    float* row = &out.channels[part.first_channel + c].data[size_t(line0 + l) * w];
                    for (unsigned x = 0; x < w; x++) {
                        row[x] = t == 1 ? half_to_float(rd<uint16_t>(q)) : t == 2 ? rd<float>(q) : float(rd<uint32_t>(q));
                        q += t == 1 ? 2 : 4;
                    }
                }
            }
        }
    }
    return true;
}

const ExrChannel* ExrImage::find(const std::string& name) const
{
    for (const ExrChannel& c : channels)
        if (c.name == name)
            return &c;
    return nullptr;
}

bool read_exr(const std::string& path, ImageRGB& out, std::string* error)
{
    ExrImage im;
    if (!read_exr_channels(path, im, error))
        return false;
    const ExrChannel *r = im.find("R"), *g = im.find("G"), *b = im.find("B"), *y = im.find("Y");
    if (!r && !y)
        return fail(error, path + ": no R, G, B or Y channels");
    out.width = im.width;
    out.height = im.height;
    out.pixels.assign(size_t(im.width) * im.height, kernel::float3{0, 0, 0});
    for (size_t i = 0; i < out.pixels.size(); i++) {
        out.pixels[i].x = r ? r->data[i] : y->data[i];
        out.pixels[i].y = g ? g->data[i] : y ? y->data[i] : 0.0f;
        out.pixels[i].z = b ? b->data[i] : y ? y->data[i] : 0.0f;
    }
    return true;
}

bool write_exr_channels(const std::string& path, const ExrImage& in, std::string* error)
{
    // Channels in alphabetical order, as the format requires.
    std::vector<const ExrChannel*> chans;
    for (const ExrChannel& c : in.channels)
        chans.push_back(&c);
    std::sort(chans.begin(), chans.end(), [](const ExrChannel* a, const ExrChannel* b) { return a->name < b->name; });
    std::vector<uint8_t> o;
    auto put = [&](const void* v, size_t n) {
        const uint8_t* b = static_cast<const uint8_t*>(v);
        o.insert(o.end(), b, b + n);
    };
    auto put_i32 = [&](int32_t v) { put(&v, 4); };
    auto put_f32 = [&](float v) { put(&v, 4); };
    auto attr = [&](const char* name, const char* type, uint32_t size) {
        put(name, std::strlen(name) + 1);
        put(type, std::strlen(type) + 1);
        put(&size, 4);
    };

    uint32_t magic = 20000630u, version = 2;
    put(&magic, 4);
    put(&version, 4);

    uint32_t chlist = 1;
    for (const ExrChannel* c : chans)
        chlist += uint32_t(c->name.size() + 1 + 16);
    attr("channels", "chlist", chlist);
    for (const ExrChannel* c : chans) {
        put(c->name.c_str(), c->name.size() + 1);
        put_i32(2); // FLOAT
        uint8_t plinear[4] = {0, 0, 0, 0};
        put(plinear, 4);
        put_i32(1);
        put_i32(1);
    }
    o.push_back(0);
    attr("compression", "compression", 1);
    o.push_back(kZip);
    int32_t W = int32_t(in.width), H = int32_t(in.height);
    for (const char* win : {"dataWindow", "displayWindow"}) {
        attr(win, "box2i", 16);
        put_i32(0);
        put_i32(0);
        put_i32(W - 1);
        put_i32(H - 1);
    }
    attr("lineOrder", "lineOrder", 1);
    o.push_back(0);
    attr("pixelAspectRatio", "float", 4);
    put_f32(1.0f);
    attr("screenWindowCenter", "v2f", 8);
    put_f32(0.0f);
    put_f32(0.0f);
    attr("screenWindowWidth", "float", 4);
    put_f32(1.0f);
    o.push_back(0);

    const int lpb = 16;
    unsigned blocks = (in.height + lpb - 1) / lpb;
    size_t table = o.size();
    o.resize(o.size() + 8 * size_t(blocks));

    std::vector<uint8_t> raw, packed;
    for (unsigned b = 0; b < blocks; b++) {
        uint64_t off = o.size();
        std::memcpy(&o[table + 8 * b], &off, 8);
        unsigned y0 = b * lpb, lines = std::min<unsigned>(lpb, in.height - y0);
        raw.clear();
        for (unsigned l = 0; l < lines; l++)
            for (const ExrChannel* c : chans) {
                const uint8_t* vb = reinterpret_cast<const uint8_t*>(&c->data[size_t(y0 + l) * in.width]);
                raw.insert(raw.end(), vb, vb + 4 * size_t(in.width));
            }
        zip_block(raw, packed);
        const std::vector<uint8_t>& data = packed.size() < raw.size() ? packed : raw;
        put_i32(int32_t(y0));
        uint32_t n = uint32_t(data.size());
        put(&n, 4);
        put(data.data(), data.size());
    }

    std::ofstream f(path, std::ios::binary);
    if (!f.write(reinterpret_cast<const char*>(o.data()), std::streamsize(o.size())))
        return fail(error, "cannot write " + path);
    return true;
}

bool write_exr(const std::string& path, const ImageRGB& img, std::string* error)
{
    ExrImage im;
    im.width = img.width;
    im.height = img.height;
    const char* names[3] = {"R", "G", "B"};
    for (int c = 0; c < 3; c++) {
        ExrChannel ch{names[c], std::vector<float>(img.pixels.size())};
        for (size_t i = 0; i < img.pixels.size(); i++)
            ch.data[i] = c == 0 ? img.pixels[i].x : c == 1 ? img.pixels[i].y : img.pixels[i].z;
        im.channels.push_back(std::move(ch));
    }
    return write_exr_channels(path, im, error);
}

} // namespace parhelion
