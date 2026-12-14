#include "slimcv/pipeline_tuning.hpp"
#include "slimcv/pipeline_cost.hpp"
#include <algorithm>
#include <atomic>
#include <charconv>
#include <cstdint>
#include <exception>
#include <mutex>
#include <stdexcept>
#include <utility>
#include <vector>

#ifndef __EMSCRIPTEN__
#include <filesystem>
#include <fstream>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <fcntl.h>
#include <sys/file.h>
#include <unistd.h>
#endif
#endif

// CMake supplies a digest of the implementation and build settings. Do not
// share standalone builds' measurements with a versioned distribution.
#ifndef SLIMCV_TUNING_VERSION
#define SLIMCV_TUNING_VERSION "standalone-" __DATE__ "-" __TIME__
#endif

namespace slimcv::pipeline {
namespace {
using std::size_t;
using std::string_view;

std::atomic<size_t> store_generation{1};

constexpr size_t max_entries = 256, max_key = 4096;
constexpr size_t checksum_bytes = 17; // sixteen hex digits and newline
constexpr size_t max_body = max_entries * (10 + 2 * max_key);

struct Record {
    std::string key;
    size_t choice, count;
    bool dirty;
};
using Records = std::vector<Record>; // oldest update first

auto lookup(Records& records, string_view key) {
    return std::find_if(records.begin(), records.end(), [&](const Record& r) { return r.key == key; });
}

bool valid(string_view key, size_t choice, size_t count) {
    return !key.empty() && key.size() <= max_key && choice < count && count <= 65535;
}

void update(Records& records, auto&& key, size_t choice, size_t count, bool dirty) {
    auto it = lookup(records, key);
    if (it == records.end()) {
        if (records.size() == max_entries) records.erase(records.begin());
        records.push_back({std::string(std::forward<decltype(key)>(key)), choice, count, dirty});
    } else if (it->choice != choice || it->count != count) {
        it->choice = choice;
        it->count = count;
        it->dirty = dirty;
        std::rotate(it, it + 1, records.end());
    }
}

// Fixed-width, locale-independent fields; the bytes of the key are opaque.
// Checksum the whole body so even truncation at a record boundary is detected.
std::uint64_t checksum(string_view body) {
    std::uint64_t hash = UINT64_C(14695981039346656037);
    for (unsigned char c : body) hash = (hash ^ c) * UINT64_C(1099511628211);
    return hash;
}

char* put_hex(char* dest, size_t width, std::uint64_t value) {
    char* end = dest + width;
    while (width) {
        dest[--width] = "0123456789abcdef"[value & 15];
        value >>= 4;
    }
    return end;
}

bool get_hex(string_view field, auto& value) {
    const auto end = field.data() + field.size();
    const auto result = std::from_chars(field.data(), end, value, 16);
    return result.ec == std::errc{} && result.ptr == end;
}

std::string encode(string_view header, const Records& records) {
    size_t bytes = header.size() + checksum_bytes;
    for (const auto& r : records) bytes += 10 + 2 * r.key.size();
    std::string text(bytes, '\0');
    auto* sum = std::copy(header.begin(), header.end(), text.data());
    sum[16] = '\n';
    auto* out = sum + checksum_bytes;
    for (const auto& r : records) {
        out = put_hex(out, 4, r.count);
        out = put_hex(out, 4, r.choice);
        *out++ = ' ';
        for (unsigned char byte : r.key) out = put_hex(out, 2, byte);
        *out++ = '\n';
    }
    put_hex(sum, 16, checksum(string_view(text).substr(header.size() + checksum_bytes)));
    return text;
}

std::optional<Records> decode(string_view header, string_view text) {
    if (text.size() > header.size() + checksum_bytes + max_body || !text.starts_with(header))
        return std::nullopt;
    text.remove_prefix(header.size());
    std::uint64_t expected;
    if (text.size() < checksum_bytes || text[16] != '\n' || !get_hex(text.substr(0, 16), expected))
        return std::nullopt;
    text.remove_prefix(checksum_bytes);
    if (checksum(text) != expected) return std::nullopt;

    Records records;
    while (!text.empty()) {
        const auto end = text.find('\n');
        size_t count, choice;
        if (records.size() == max_entries || end > 9 + 2 * max_key || end < 11 || end % 2 == 0 ||
            text[8] != ' ' || !get_hex(text.substr(0, 4), count) || !get_hex(text.substr(4, 4), choice))
            return std::nullopt;
        std::string key;
        key.reserve((end - 9) / 2);
        for (size_t i = 9; i < end; i += 2) {
            unsigned char byte;
            if (!get_hex(text.substr(i, 2), byte)) return std::nullopt;
            key.push_back(static_cast<char>(byte));
        }
        if (!valid(key, choice, count) || lookup(records, key) != records.end()) return std::nullopt;
        records.push_back({std::move(key), choice, count, false});
        text.remove_prefix(end + 1);
    }
    return records;
}

#ifdef __EMSCRIPTEN__
using Path = std::string;
#else
using Path = std::filesystem::path;

Path environment_path() {
#ifdef _WIN32
    constexpr auto name = L"SLIMCV_TUNING_PATH";
    const auto length = GetEnvironmentVariableW(name, nullptr, 0);
    if (!length) return {};
    std::wstring value(length, L'\0');
    const auto size = GetEnvironmentVariableW(name, value.data(), length);
    if (size >= length) throw std::runtime_error("SLIMCV_TUNING_PATH changed during initialization");
    value.resize(size);
    return value;
#else
    const char* value = std::getenv("SLIMCV_TUNING_PATH");
    return value ? value : "";
#endif
}

// Use a stable sibling, not the cache inode replaced by each commit. Never
// unlink the lock: another process may already be waiting on its handle.
class FileLock {
#ifdef _WIN32
    HANDLE handle;
    OVERLAPPED range{};
#else
    int fd;
#endif
public:
    explicit FileLock(Path file) {
        file += ".lock";
#ifdef _WIN32
        handle = CreateFileW(file.c_str(), GENERIC_READ | GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE,
                             nullptr, OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (handle != INVALID_HANDLE_VALUE) {
            if (LockFileEx(handle, LOCKFILE_EXCLUSIVE_LOCK, 0, 1, 0, &range)) return;
            CloseHandle(handle);
        }
#else
        fd = ::open(file.c_str(), O_RDWR | O_CREAT | O_CLOEXEC | O_NOFOLLOW, 0600);
        if (fd >= 0) {
            if (::flock(fd, LOCK_EX) == 0) return;
            ::close(fd);
        }
#endif
        throw std::runtime_error("cannot lock SlimCV tuning file");
    }
    FileLock(const FileLock&) = delete;
    FileLock& operator=(const FileLock&) = delete;
    ~FileLock() {
#ifdef _WIN32
        UnlockFileEx(handle, 0, 1, 0, &range);
        CloseHandle(handle);
#else
        ::close(fd);
#endif
    }
};

void replace_file(const Path& file, string_view text) {
#ifdef _WIN32
    auto tmp = file;
    tmp += ".tmp." + std::to_string(GetCurrentProcessId()) + "." + std::to_string(GetTickCount64());
    HANDLE out = CreateFileW(tmp.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_NEW, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (out == INVALID_HANDLE_VALUE) throw std::runtime_error("cannot create temporary SlimCV tuning file");
    DWORD written = 0;
    const bool synced = WriteFile(out, text.data(), static_cast<DWORD>(text.size()), &written, nullptr)
                     && written == text.size() && FlushFileBuffers(out);
    if (CloseHandle(out) && synced && MoveFileExW(tmp.c_str(), file.c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH))
        return;
    DeleteFileW(tmp.c_str());
#else
    auto tmp = file.string() + ".tmp.XXXXXX";
    const int fd = ::mkstemp(tmp.data());
    if (fd < 0) throw std::runtime_error("cannot create temporary SlimCV tuning file");
    while (!text.empty()) {
        auto n = ::write(fd, text.data(), text.size());
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) break;
        text.remove_prefix(static_cast<size_t>(n));
    }
    const bool synced = text.empty() && ::fsync(fd) == 0;
    if (::close(fd) == 0 && synced && ::rename(tmp.c_str(), file.c_str()) == 0) {
        // The file's fsync does not make its new directory entry durable.
        const int dir = ::open(file.parent_path().c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
        if (dir < 0) throw std::runtime_error("cannot open SlimCV tuning directory for sync");
        const bool durable = ::fsync(dir) == 0;
        if (::close(dir) != 0 || !durable) throw std::runtime_error("cannot sync SlimCV tuning directory");
        return;
    }
    ::unlink(tmp.c_str());
#endif
    throw std::runtime_error("cannot commit SlimCV tuning file");
}
#endif

struct Store {
    std::mutex mutex;
    // In-memory lookups need no hardware discovery. Import can validate a
    // snapshot outside the store lock; keep the header alive through flush.
    std::once_flag header_once;
    std::string signature;
    const std::string& header() {
        std::call_once(header_once, [&] {
            signature = "slimcv-tuning-v1 version=" SLIMCV_TUNING_VERSION " hardware=" + hardware_key() + '\n';
        });
        return signature;
    }
    Records records;
    Path file;
    const char* status = "memory";
    std::uint64_t hits = 0, misses = 0;

#ifndef __EMSCRIPTEN__
    bool initialized = false;
    std::exception_ptr init_error;
#ifndef _WIN32
    pid_t owner = ::getpid();
#endif

    // A fork copies the parent's pending updates. Neither an explicit path
    // change nor a child that only runs exit handlers may publish them.
    bool inherited() const {
#ifdef _WIN32
        return false;
#else
        return !file.empty() && owner != ::getpid();
#endif
    }

    Records read_file(const Path& path, const char*& state) {
        const auto type = std::filesystem::symlink_status(path).type();
        if (type == std::filesystem::file_type::not_found) {
            state = "missing";
            return {};
        }
        if (type != std::filesystem::file_type::regular)
            throw std::runtime_error("SlimCV tuning path must be a regular file");
        // A new store needs no hardware identity until it actually writes
        // a snapshot. Always validate the full signature before using a hint.
        const auto& prefix = header();
        const auto size = std::filesystem::file_size(path);
        if (size <= prefix.size() + checksum_bytes + max_body) {
            std::ifstream in(path, std::ios::binary);
            std::string text(static_cast<size_t>(size), '\0');
            if (!in.read(text.data(), static_cast<std::streamsize>(size)))
                throw std::runtime_error("cannot read SlimCV tuning file");
            if (auto initial = decode(prefix, text)) {
                state = "loaded";
                return std::move(*initial);
            }
        }
        state = "discarded";
        return {};
    }

    ~Store() {
        // Explicit flush reports failures; normal exit can only be best effort.
        try {
            std::lock_guard guard(mutex);
            flush();
        } catch (const std::exception&) {}
    }
#endif

    void flush() {
#ifndef __EMSCRIPTEN__
        if (file.empty() || inherited() || std::none_of(records.begin(), records.end(), [](const Record& r) { return r.dirty; }))
            return;
        FileLock lock(file);
        // Re-read under lock. Only this process's changes may supersede values
        // committed since its initial read. Keep pending changes on failure.
        const char* disk_status;
        auto merged = read_file(file, disk_status);
        for (const auto& r : records)
            if (r.dirty) update(merged, r.key, r.choice, r.count, false);
        replace_file(file, encode(header(), merged));
        records = std::move(merged);
        status = "saved";
#endif
    }

    void select(Path target) {
        flush();
        Records initial;
        const char* new_status = "memory";
        if (!target.empty()) {
#ifdef __EMSCRIPTEN__
            throw std::invalid_argument("use import_tuning and export_tuning for browser storage");
#else
            target = std::filesystem::absolute(target);
            FileLock lock(target);
            initial = read_file(target, new_status);
#endif
        }
        file = std::move(target);
        records = std::move(initial);
        status = new_status;
        hits = misses = 0;
#ifndef __EMSCRIPTEN__
        initialized = true;
        init_error = nullptr;
#ifndef _WIN32
        owner = ::getpid();
#endif
#endif
    }

    std::unique_lock<std::mutex> access() {
        std::unique_lock guard(mutex);
#ifndef __EMSCRIPTEN__
        if (!initialized || inherited()) {
            try {
                select(initialized ? file : environment_path());
            } catch (const std::runtime_error&) {
                // Keep execution memory-only, but surface the cause on explicit flush.
                init_error = std::current_exception();
                file.clear();
                records.clear();
                hits = misses = 0;
                status = "unavailable";
                initialized = true;
            }
        }
#endif
        return guard;
    }
};

Store& store() {
    static Store instance;
    return instance;
}
} // namespace

void set_tuning_path(const std::string& path) {
    if (path.find('\0') != std::string::npos) throw std::invalid_argument("NUL in SlimCV tuning path");
    auto& s = store();
    std::lock_guard guard(s.mutex);
#ifdef _WIN32
    s.select(std::u8string(path.begin(), path.end()));
#else
    s.select(path);
#endif
    store_generation.fetch_add(1, std::memory_order_release);
}

std::size_t tuning_generation() noexcept {
    return store_generation.load(std::memory_order_acquire);
}

void flush_tuning() {
    auto& s = store();
    auto guard = s.access();
#ifndef __EMSCRIPTEN__
    if (s.init_error) std::rethrow_exception(s.init_error);
#endif
    s.flush();
}

std::string tuning_report() {
    auto& s = store();
    auto guard = s.access();
    return s.header() + "persistent=" + (s.file.empty() ? "no" : "yes") + " status=" + s.status +
           " entries=" + std::to_string(s.records.size()) + " hits=" + std::to_string(s.hits) +
           " misses=" + std::to_string(s.misses);
}

std::string export_tuning() {
    auto& s = store();
    auto guard = s.access();
    return encode(s.header(), s.records);
}

void import_tuning(const std::string& snapshot) {
    auto& s = store();
    auto imported = decode(s.header(), snapshot);
    if (!imported) throw std::invalid_argument("invalid or incompatible SlimCV tuning snapshot");
    auto guard = s.access();
    for (auto& r : *imported) update(s.records, std::move(r.key), r.choice, r.count, !s.file.empty());
}

std::optional<size_t> load_choice(string_view key, size_t count) {
    if (!valid(key, 0, count)) return std::nullopt;
    auto& s = store();
    auto guard = s.access();
    auto it = lookup(s.records, key);
    if (it != s.records.end() && it->count == count) {
        ++s.hits;
        return it->choice;
    }
    ++s.misses;
    return std::nullopt;
}

void save_choice(string_view key, size_t choice, size_t count) {
    if (!valid(key, choice, count)) return;
    auto& s = store();
    auto guard = s.access();
    update(s.records, key, choice, count, !s.file.empty());
}
} // namespace slimcv::pipeline
