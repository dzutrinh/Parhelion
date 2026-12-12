#pragma once
// A small JSON writer for the command-line tools' --json reports.
//
//   JsonWriter w;
//   w.begin_object();
//   w.key("spp").value(64);
//   w.key("passes").begin_array().value("depth").end_array();
//   w.end_object();
//   w.str(); // {"spp": 64, "passes": ["depth"]}
//
// Non-finite numbers are written as null.

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>
#include <unistd.h>
#include <vector>

namespace parhelion {

class JsonWriter {
public:
    JsonWriter& begin_object() { return open('{'); }
    JsonWriter& end_object() { return close('}'); }
    JsonWriter& begin_array() { return open('['); }
    JsonWriter& end_array() { return close(']'); }

    // The next value's key (inside an object).
    JsonWriter& key(const std::string& k)
    {
        separate();
        quote(k);
        s_ += ": ";
        after_key_ = true;
        return *this;
    }

    JsonWriter& value(const std::string& v)
    {
        separate();
        quote(v);
        return *this;
    }
    JsonWriter& value(const char* v) { return v ? value(std::string(v)) : null(); }
    JsonWriter& value(bool v)
    {
        separate();
        s_ += v ? "true" : "false";
        return *this;
    }
    JsonWriter& value(double v)
    {
        separate();
        if (!std::isfinite(v)) {
            s_ += "null";
            return *this;
        }
        char buf[32];
        std::snprintf(buf, sizeof buf, "%.9g", v);
        s_ += buf;
        return *this;
    }
    JsonWriter& value(float v) { return value(double(v)); }
    JsonWriter& value(int v) { return value((long long)v); }
    JsonWriter& value(unsigned v) { return value((unsigned long long)v); }
    JsonWriter& value(long v) { return value((long long)v); }
    JsonWriter& value(unsigned long v) { return value((unsigned long long)v); }
    JsonWriter& value(long long v)
    {
        separate();
        s_ += std::to_string(v);
        return *this;
    }
    JsonWriter& value(unsigned long long v)
    {
        separate();
        s_ += std::to_string(v);
        return *this;
    }
    JsonWriter& null()
    {
        separate();
        s_ += "null";
        return *this;
    }

    // key(k).value(v) in one call.
    template <class T> JsonWriter& kv(const std::string& k, const T& v) { return key(k).value(v); }

    const std::string& str() const { return s_; }

private:
    std::string s_;
    std::vector<bool> first_; // per open container: no element written yet
    bool after_key_ = false;

    void separate()
    {
        if (after_key_) {
            after_key_ = false;
            return;
        }
        if (!first_.empty()) {
            if (!first_.back())
                s_ += ", ";
            first_.back() = false;
        }
    }
    JsonWriter& open(char c)
    {
        separate();
        s_ += c;
        first_.push_back(true);
        return *this;
    }
    JsonWriter& close(char c)
    {
        first_.pop_back();
        s_ += c;
        return *this;
    }
    void quote(const std::string& v)
    {
        s_ += '"';
        for (unsigned char c : v) {
            switch (c) {
            case '"': s_ += "\\\""; break;
            case '\\': s_ += "\\\\"; break;
            case '\n': s_ += "\\n"; break;
            case '\r': s_ += "\\r"; break;
            case '\t': s_ += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof buf, "\\u%04x", c);
                    s_ += buf;
                } else {
                    s_ += char(c);
                }
            }
        }
        s_ += '"';
    }
};

// Where a --json report goes: a file, or "-" for standard output. With "-",
// call redirect() before anything is printed: it keeps the real standard
// output for the report and sends everything else printed there to standard
// error, so stdout holds exactly one JSON document.
class JsonSink {
public:
    explicit JsonSink(std::string path) : path_(std::move(path)) {}

    bool enabled() const { return !path_.empty(); }

    void redirect()
    {
        if (path_ != "-" || out_)
            return;
        std::fflush(stdout);
        int fd = dup(1);
        dup2(2, 1);
        out_ = fdopen(fd, "w");
    }

    // Writes the report (one line). Returns false if the file can't be written.
    bool write(const JsonWriter& w)
    {
        if (!enabled())
            return true;
        FILE* f = path_ == "-" ? out_ : std::fopen(path_.c_str(), "w");
        if (!f)
            return false;
        std::fputs(w.str().c_str(), f);
        std::fputc('\n', f);
        bool ok = std::fflush(f) == 0;
        if (f != out_)
            ok = std::fclose(f) == 0 && ok;
        return ok;
    }

private:
    std::string path_;
    FILE* out_ = nullptr;
};

} // namespace parhelion
