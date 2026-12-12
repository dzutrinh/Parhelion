#pragma once

// Small JSON DOM for the glTF loader. Parses all of RFC 8259; numbers are
// stored as double. Not a general-purpose library: no serialisation, no
// streaming, errors throw std::runtime_error with a byte offset.

#include <map>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace parhelion::json {

class Value {
public:
    enum class Type { Null, Bool, Number, String, Array, Object };

    Type type() const { return type_; }
    bool is_null() const { return type_ == Type::Null; }
    bool is_object() const { return type_ == Type::Object; }
    bool is_array() const { return type_ == Type::Array; }

    // Accessors return the fallback when the type does not match.
    double num(double fallback = 0.0) const { return type_ == Type::Number ? number_ : fallback; }
    bool boolean(bool fallback = false) const { return type_ == Type::Bool ? bool_ : fallback; }
    const std::string& str() const { return string_; }
    const std::vector<Value>& arr() const { return array_; }
    size_t size() const { return array_.size(); }
    const Value& operator[](size_t i) const { return i < array_.size() ? array_[i] : null(); }

    // Object member, or a null value if absent.
    const Value& operator[](std::string_view key) const;
    bool has(std::string_view key) const;
    const std::map<std::string, Value, std::less<>>& members() const { return object_; }

    static const Value& null();
    static Value parse(std::string_view text);

private:
    friend class Parser;
    Type type_ = Type::Null;
    bool bool_ = false;
    double number_ = 0.0;
    std::string string_;
    std::vector<Value> array_;
    std::map<std::string, Value, std::less<>> object_;
};

} // namespace parhelion::json
