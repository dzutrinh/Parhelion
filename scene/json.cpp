#include "scene/json.h"

#include <cstdlib>
#include <stdexcept>

namespace parhelion::json {

const Value& Value::null()
{
    static const Value v;
    return v;
}

const Value& Value::operator[](std::string_view key) const
{
    if (type_ != Type::Object)
        return null();
    auto it = object_.find(key);
    return it == object_.end() ? null() : it->second;
}

bool Value::has(std::string_view key) const
{
    return type_ == Type::Object && object_.find(key) != object_.end();
}

class Parser {
public:
    explicit Parser(std::string_view s) : s_(s) {}

    Value parse_document()
    {
        Value v = parse_value(0);
        ws();
        if (i_ != s_.size())
            error("trailing characters");
        return v;
    }

private:
    [[noreturn]] void error(const char* what) const
    {
        throw std::runtime_error(std::string("JSON: ") + what + " at byte " + std::to_string(i_));
    }

    void ws()
    {
        while (i_ < s_.size() && (s_[i_] == ' ' || s_[i_] == '\t' || s_[i_] == '\n' || s_[i_] == '\r'))
            i_++;
    }

    bool consume(std::string_view lit)
    {
        if (s_.substr(i_, lit.size()) == lit) {
            i_ += lit.size();
            return true;
        }
        return false;
    }

    Value parse_value(int depth)
    {
        if (depth > 256)
            error("nesting too deep");
        ws();
        if (i_ >= s_.size())
            error("unexpected end");
        Value v;
        char c = s_[i_];
        if (c == '{') {
            v.type_ = Value::Type::Object;
            i_++;
            ws();
            if (i_ < s_.size() && s_[i_] == '}') {
                i_++;
                return v;
            }
            for (;;) {
                ws();
                if (i_ >= s_.size() || s_[i_] != '"')
                    error("expected key");
                std::string key = parse_string();
                ws();
                if (i_ >= s_.size() || s_[i_] != ':')
                    error("expected ':'");
                i_++;
                v.object_[std::move(key)] = parse_value(depth + 1);
                ws();
                if (i_ < s_.size() && s_[i_] == ',') {
                    i_++;
                    continue;
                }
                if (i_ < s_.size() && s_[i_] == '}') {
                    i_++;
                    return v;
                }
                error("expected ',' or '}'");
            }
        }
        if (c == '[') {
            v.type_ = Value::Type::Array;
            i_++;
            ws();
            if (i_ < s_.size() && s_[i_] == ']') {
                i_++;
                return v;
            }
            for (;;) {
                v.array_.push_back(parse_value(depth + 1));
                ws();
                if (i_ < s_.size() && s_[i_] == ',') {
                    i_++;
                    continue;
                }
                if (i_ < s_.size() && s_[i_] == ']') {
                    i_++;
                    return v;
                }
                error("expected ',' or ']'");
            }
        }
        if (c == '"') {
            v.type_ = Value::Type::String;
            v.string_ = parse_string();
            return v;
        }
        if (consume("true")) {
            v.type_ = Value::Type::Bool;
            v.bool_ = true;
            return v;
        }
        if (consume("false")) {
            v.type_ = Value::Type::Bool;
            return v;
        }
        if (consume("null"))
            return v;
        if (c == '-' || (c >= '0' && c <= '9')) {
            std::string num;
            while (i_ < s_.size() && std::string_view("+-.eE0123456789").find(s_[i_]) != std::string_view::npos)
                num.push_back(s_[i_++]);
            char* end = nullptr;
            v.type_ = Value::Type::Number;
            v.number_ = std::strtod(num.c_str(), &end);
            if (end != num.c_str() + num.size())
                error("bad number");
            return v;
        }
        error("unexpected character");
    }

    static void utf8(std::string& out, uint32_t cp)
    {
        if (cp < 0x80) {
            out.push_back(char(cp));
        } else if (cp < 0x800) {
            out.push_back(char(0xC0 | (cp >> 6)));
            out.push_back(char(0x80 | (cp & 0x3F)));
        } else if (cp < 0x10000) {
            out.push_back(char(0xE0 | (cp >> 12)));
            out.push_back(char(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back(char(0x80 | (cp & 0x3F)));
        } else {
            out.push_back(char(0xF0 | (cp >> 18)));
            out.push_back(char(0x80 | ((cp >> 12) & 0x3F)));
            out.push_back(char(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back(char(0x80 | (cp & 0x3F)));
        }
    }

    uint32_t hex4()
    {
        if (i_ + 4 > s_.size())
            error("bad \\u escape");
        uint32_t v = 0;
        for (int k = 0; k < 4; k++) {
            char h = s_[i_++];
            v <<= 4;
            if (h >= '0' && h <= '9') v |= uint32_t(h - '0');
            else if (h >= 'a' && h <= 'f') v |= uint32_t(h - 'a' + 10);
            else if (h >= 'A' && h <= 'F') v |= uint32_t(h - 'A' + 10);
            else error("bad \\u escape");
        }
        return v;
    }

    std::string parse_string()
    {
        i_++; // opening quote
        std::string out;
        while (i_ < s_.size()) {
            char c = s_[i_++];
            if (c == '"')
                return out;
            if (c != '\\') {
                out.push_back(c);
                continue;
            }
            if (i_ >= s_.size())
                break;
            char e = s_[i_++];
            switch (e) {
            case '"': out.push_back('"'); break;
            case '\\': out.push_back('\\'); break;
            case '/': out.push_back('/'); break;
            case 'b': out.push_back('\b'); break;
            case 'f': out.push_back('\f'); break;
            case 'n': out.push_back('\n'); break;
            case 'r': out.push_back('\r'); break;
            case 't': out.push_back('\t'); break;
            case 'u': {
                uint32_t cp = hex4();
                if (cp >= 0xD800 && cp < 0xDC00 && consume("\\u")) {
                    uint32_t lo = hex4();
                    cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                }
                utf8(out, cp);
                break;
            }
            default: error("bad escape");
            }
        }
        error("unterminated string");
    }

    std::string_view s_;
    size_t i_ = 0;
};

Value Value::parse(std::string_view text)
{
    return Parser(text).parse_document();
}

} // namespace parhelion::json
