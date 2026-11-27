#pragma once

#include <cstddef>
#include <memory>
#include <string>

namespace strata::inkling {

struct Weight {
    const void* data;
    int type;
    int cols;
    int rows;
    int planes;
    std::size_t bytes;
};

// A reference pack pins the GGUF manifest, not the tensor payload. The source
// GGUF must remain unchanged and accessible for the lifetime of this object.
class Pack {
public:
    explicit Pack(const std::string& path);
    ~Pack();
    Pack(const Pack&) = delete;
    Pack& operator=(const Pack&) = delete;
    Pack(Pack&&) noexcept;
    Pack& operator=(Pack&&) noexcept;

    Weight get(const std::string& name) const;
    const std::string& source_path() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace strata::inkling
