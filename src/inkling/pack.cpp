#include "pack.hpp"

#include "strata/artifact/gguf_reader.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <vector>

namespace strata::inkling {
namespace {

[[noreturn]] void fail(const std::string& message) { throw std::runtime_error("Inkling pack: " + message); }

uint64_t le(const unsigned char* p, unsigned n) {
    uint64_t value = 0;
    for (unsigned i = 0; i < n; ++i) value |= uint64_t(p[i]) << (8 * i);
    return value;
}

void read_exact(std::istream& in, char* data, std::size_t size) {
    if (!in.read(data, static_cast<std::streamsize>(size))) fail("truncated file");
}

bool integer_type(MetaType t) {
    return t == MetaType::U8 || t == MetaType::I8 || t == MetaType::U16 || t == MetaType::I16 ||
           t == MetaType::U32 || t == MetaType::I32 || t == MetaType::U64 || t == MetaType::I64;
}

void number(const GgufFile& gguf, const std::string& key, uint64_t expected) {
    const auto* v = gguf.get(key);
    if (!v || !integer_type(v->type) || v->u != expected) fail("invalid metadata " + key);
}

void layer_array(const GgufFile& gguf, const std::string& key, uint64_t expected) {
    const auto* v = gguf.get(key);
    if (!v || v->type != MetaType::ARRAY || !integer_type(v->elem) || v->count != 24 || v->items.size() != 24)
        fail("invalid metadata " + key);
    for (const auto& item : v->items)
        if (!integer_type(item.type) || item.u != expected) fail("invalid metadata " + key);
}

struct Expected { std::vector<uint64_t> shape; uint32_t type; };
using Schema = std::unordered_map<std::string, Expected>;

Schema schema() {
    Schema s;
    auto add = [&](const std::string& name, std::initializer_list<uint64_t> shape, uint32_t type) {
        s.emplace(name, Expected{shape, type});
    };
    add("output.weight", {2304, 201024}, 13);
    add("output_norm.weight", {2304}, 0);
    add("output_res_query.weight", {2304}, 0);
    add("token_embd.weight", {2304, 201024}, 8);
    add("token_embd_norm.weight", {2304}, 0);
    for (int i = 0; i < 24; ++i) {
        const std::string p = "blk." + std::to_string(i) + ".";
        add(p + "attn_gate.weight", {2304, 3072}, 8);
        add(p + "attn_k.weight", {2304, 1024}, 8);
        add(p + "attn_k_conv.weight", {4, 1024}, 0);
        add(p + "attn_output.weight", {3072, 2304}, 8);
        add(p + "attn_post_conv.weight", {4, 2304}, 0);
        add(p + "attn_q.weight", {2304, 3072}, 8);
        add(p + "attn_q_clip.weight", {128, 24}, 0);
        add(p + "attn_rel.weight", {2304, 384}, 8);
        add(p + "attn_rel_bias.weight", {16, 1024}, 0);
        add(p + "attn_rel_clip.weight", {16, 24}, 0);
        add(p + "attn_sink_proj.weight", {2304, 24}, 0);
        add(p + "attn_v.weight", {2304, 1024}, 8);
        add(p + "attn_v_conv.weight", {4, 1024}, 0);
        add(p + "exp_probs_b.bias", {128}, 0);
        add(p + "ffn_down_exps.weight", {1152, 2304, 128}, 2);
        add(p + "ffn_gate_inp.weight", {2304, 128}, 0);
        add(p + "ffn_gate_up_exps.weight", {2304, 2304, 128}, i < 4 ? 11 : 10);
        add(p + "ffn_norm.weight", {2304}, 0);
        add(p + "ffn_post_conv.weight", {4, 2304}, 0);
        add(p + "ffn_res_query.weight", {2304}, 0);
        if (i % 6 == 5) {
            add(p + "attn_k_conv_proj.weight", {2304, 32}, 0);
            add(p + "attn_k_inp_norm.weight", {2304}, 0);
            add(p + "attn_q_inp_norm.weight", {2304}, 0);
            add(p + "attn_res_query.weight", {2304, 3}, 0);
            add(p + "attn_v_conv_proj.weight", {2304, 32}, 0);
            add(p + "attn_v_inp_norm.weight", {2304}, 0);
        } else {
            add(p + "attn_norm.weight", {2304}, 0);
            if (i != 0) add(p + "attn_res_query.weight", {2304}, 0);
        }
        if (i >= 6 && i < 18) {
            for (const char* part : {"ffn", "k", "q", "v"}) {
                const std::string ctrl = p + "loop_" + part + "_ctrl_";
                add(ctrl + "down.weight", {4608, 64}, 0);
                add(ctrl + "forget.weight", {64, 2304}, 0);
                add(ctrl + "gain.weight", {64, 2304}, 0);
            }
            add(p + "loop_msg_query.weight", {2304, 4}, 0);
        }
    }
    return s;
}

void validate(const GgufFile& gguf) {
    const auto* arch = gguf.get("general.architecture");
    if (!arch || arch->type != MetaType::STRING || arch->s != "inkling2_loop") fail("invalid architecture");
    const std::string p = "inkling2_loop.";
    for (const auto& item : std::initializer_list<std::pair<const char*, uint64_t>>{
             {"block_count", 24}, {"embedding_length", 2304}, {"feed_forward_length", 1152},
             {"vocab_size_unpadded", 200058}, {"vocab_size", 201024}, {"expert_count", 128},
             {"expert_used_count", 8}, {"expert_feed_forward_length", 1152},
             {"attention.key_length", 128}, {"attention.value_length", 128},
             {"attention.key_length_swa", 128}, {"attention.value_length_swa", 128},
             {"attention.sliding_window", 1024}, {"attention.relative_extent", 1024},
             {"attention.relative_length", 16}, {"shortconv.l_cache", 4}, {"attn_res.block_size", 6},
             {"attention.log_scale_floor", 8192}, {"rope.dimension_count", 0},
             {"loop.start", 6}, {"loop.end", 18}, {"loop.count", 3}, {"loop.gate_rank", 64}})
        number(gguf, p + item.first, item.second);
    for (const auto& item : std::initializer_list<std::pair<const char*, float>>{
             {"attention.layer_norm_rms_epsilon", 1e-6f}, {"expert_weights_scale", 8.f},
             {"activation.situ_beta", 4.f}, {"activation.situ_linear_beta", 25.f},
             {"final_logit_softcapping", 30.f}, {"attention.qk_clip", 22.6274166f},
             {"attention.relative_clip", 8.f}, {"attention.log_scale_alpha", 0.1f}}) {
        const auto* v = gguf.get(p + item.first);
        if (!v || v->type != MetaType::F32 || v->f != item.second) fail("invalid metadata " + p + item.first);
    }
    const auto* varying = gguf.get(p + "loop.varying");
    if (!varying || varying->type != MetaType::BOOL || varying->u) fail("varying loops are unsupported");
    const auto* pattern = gguf.get(p + "attention.sliding_window_pattern");
    if (!pattern || pattern->type != MetaType::ARRAY || pattern->elem != MetaType::BOOL ||
        pattern->items.size() != 24) fail("invalid sliding-window pattern");
    for (int i = 0; i < 24; ++i)
        if (pattern->items[i].type != MetaType::BOOL || pattern->items[i].u != uint64_t(i % 6 != 5))
            fail("invalid sliding-window pattern");
    // 24 physical blocks plus two additional passes over [6,18) = 48 effective blocks.
    layer_array(gguf, p + "attention.head_count", 24);
    layer_array(gguf, p + "attention.head_count_kv", 8);
    const auto expected = schema();
    if (gguf.tensors().size() != expected.size()) fail("unexpected tensor count");
    if (gguf.data_start() > gguf.file_size() || !gguf.alignment()) fail("invalid GGUF data region");
    const uint64_t available = gguf.file_size() - gguf.data_start();
    std::vector<std::pair<uint64_t, uint64_t>> ranges;
    ranges.reserve(expected.size());
    for (const auto& tensor : gguf.tensors()) {
        const auto it = expected.find(tensor.name);
        if (it == expected.end() || tensor.type != it->second.type || tensor.shape != it->second.shape)
            fail("invalid tensor " + tensor.name);
        const uint64_t bytes = tensor_payload_bytes(tensor);
        if (!bytes || tensor.offset % gguf.alignment() || tensor.offset > available || bytes > available - tensor.offset)
            fail("invalid tensor range " + tensor.name);
        ranges.emplace_back(tensor.offset, tensor.offset + bytes);
    }
    std::sort(ranges.begin(), ranges.end());
    for (std::size_t i = 1; i < ranges.size(); ++i)
        if (ranges[i].first < ranges[i - 1].second) fail("overlapping tensor ranges");
}

} // namespace

struct Pack::Impl {
    std::string source;
    std::unique_ptr<GgufFile> gguf;
    std::unordered_map<std::string, const TensorInfo*> tensors;
};

Pack::Pack(const std::string& path) : impl_(std::make_unique<Impl>()) {
    std::ifstream in(path, std::ios::binary);
    if (!in) fail("cannot open " + path);
    std::array<unsigned char, 40> header{};
    read_exact(in, reinterpret_cast<char*>(header.data()), header.size());
    const std::array<unsigned char, 8> magic{'I', 'N', 'K', 'L', 'P', 'K', '1', 0};
    if (!std::equal(magic.begin(), magic.end(), header.begin()) || le(header.data() + 8, 4) != 1 ||
        le(header.data() + 12, 4) != 0) fail("unsupported header");
    const uint64_t source_size = le(header.data() + 16, 8);
    const uint64_t manifest_size = le(header.data() + 24, 8);
    const uint64_t path_size = le(header.data() + 32, 8);
    if (!path_size || path_size > 1024 * 1024 || !manifest_size || manifest_size > 256 * 1024 * 1024 ||
        manifest_size > source_size) fail("invalid header lengths");
    std::string relative(static_cast<std::size_t>(path_size), '\0');
    read_exact(in, relative.data(), relative.size());
    const auto rel = std::filesystem::path(std::u8string(relative.begin(), relative.end()));
    if (relative.find('\0') != std::string::npos || rel.is_absolute() || rel.has_root_name()) fail("invalid source path");
    impl_->source = std::filesystem::absolute(std::filesystem::path(path)).parent_path().append(rel.string()).lexically_normal().string();
    impl_->gguf = std::make_unique<GgufFile>(impl_->source);
    if (impl_->gguf->file_size() != source_size || impl_->gguf->data_start() != manifest_size)
        fail("source size or manifest length changed");
    std::ifstream source(impl_->source, std::ios::binary);
    if (!source) fail("cannot open source " + impl_->source);
    std::array<char, 65536> a{}, b{};
    for (uint64_t left = manifest_size; left;) {
        const auto n = static_cast<std::size_t>(std::min<uint64_t>(left, a.size()));
        read_exact(in, a.data(), n);
        read_exact(source, b.data(), n);
        if (!std::equal(a.begin(), a.begin() + n, b.begin())) fail("source manifest changed");
        left -= n;
    }
    if (in.peek() != std::char_traits<char>::eof()) fail("trailing pack bytes");
    validate(*impl_->gguf);
    for (const auto& t : impl_->gguf->tensors()) impl_->tensors.emplace(t.name, &t);
}

Pack::~Pack() = default;
Pack::Pack(Pack&&) noexcept = default;
Pack& Pack::operator=(Pack&&) noexcept = default;

Weight Pack::get(const std::string& name) const {
    const auto it = impl_->tensors.find(name);
    if (it == impl_->tensors.end()) fail("missing tensor " + name);
    const auto& t = *it->second;
    return {impl_->gguf->tensor_data(t), static_cast<int>(t.type), static_cast<int>(t.shape[0]),
            t.shape.size() > 1 ? static_cast<int>(t.shape[1]) : 1,
            t.shape.size() > 2 ? static_cast<int>(t.shape[2]) : 1,
            static_cast<std::size_t>(tensor_payload_bytes(t))};
}

const std::string& Pack::source_path() const { return impl_->source; }

} // namespace strata::inkling
