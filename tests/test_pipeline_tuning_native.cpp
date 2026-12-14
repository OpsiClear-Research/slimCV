#include <slimcv/pipeline_tuning.hpp>
#include <array>
#include <cassert>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#ifdef _WIN32
#include <process.h>
#else
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace {
using namespace slimcv::pipeline;
namespace fs = std::filesystem;

std::string utf8(const fs::path& path) {
    const auto bytes = path.u8string();
    return {bytes.begin(), bytes.end()};
}

template<class Error, class F> void rejects(F&& f) {
    try {
        f();
    } catch (const Error&) {
        return;
    }
    assert(false && "expected an exception");
}

std::string incompatible(std::string text, std::string_view field) {
    const auto pos = text.find(field);
    assert(pos != std::string::npos);
    char& first = text.at(pos + field.size());
    first = first == '0' ? '1' : '0';
    return text;
}

void snapshots() {
    set_tuning_path("");
    const std::string binary("a\0 \n\xff", 5);
    save_choice("a", 1, 2);
    save_choice(binary, 2, 3);
    save_choice("a", 2, 2);
    save_choice("a", 0, 0);
    save_choice("", 1, 2);
    save_choice(std::string(4097, 'k'), 1, 2);
    save_choice("large-count", 1, 65536);
    assert(!load_choice("a", 3) && load_choice("a", 2) == 1);
    assert(!load_choice("", 2) && !load_choice("large-count", 65536));
    assert(tuning_report().find("entries=2") != std::string::npos);
    const auto text = export_tuning();
    const auto previous = tuning_generation();
    set_tuning_path("");
    const auto current = tuning_generation();
    assert(current != previous);
    save_choice("untouched", 0, 1);
    auto corrupted = text;
    corrupted[corrupted.size() - 2] = '0'; // still hex; changes a byte of the key
    const auto truncated = text.substr(0, text.rfind('\n', text.size() - 2) + 1);
    for (const auto& invalid : {corrupted, truncated, incompatible(text, "hardware="),
                                incompatible(text, "version="), std::string{}}) {
        rejects<std::invalid_argument>([&] { import_tuning(invalid); });
        assert(!load_choice("a", 2) && load_choice("untouched", 1) == 0);
    }
    import_tuning(text);
    assert(load_choice(binary, 3) == 2 && load_choice("a", 2) == 1);
    assert(load_choice("untouched", 1) == 0);
    rejects<std::invalid_argument>([&] { set_tuning_path(binary); });
    assert(tuning_generation() == current);

    // Bound both the number of profiles and individual records, and exercise
    // the largest legal key and choice through a serialized round trip.
    for (int i = 0; i < 1024; ++i) save_choice(std::to_string(i), 0, 2);
    const std::string longest(4096, '\xff');
    save_choice(longest, 65534, 65535);
    const auto full = export_tuning();
    set_tuning_path("");
    import_tuning(full);
    assert(!load_choice("0", 2) && load_choice("1023", 2) == 0);
    assert(load_choice(longest, 65535) == 65534);
}

void recovery(const fs::path& file) {
    const auto path = utf8(file);
    set_tuning_path(path);
    const auto generation = tuning_generation();
    save_choice("old", 2, 3);
    assert(!fs::exists(file));
    flush_tuning();
    assert(tuning_generation() == generation);
    set_tuning_path(path);
    assert(tuning_generation() != generation);
    assert(load_choice("old", 3) == 2);
    const auto snapshot = export_tuning();
    set_tuning_path("");
    for (const auto& invalid : {incompatible(snapshot, "hardware="), incompatible(snapshot, "version="),
                                snapshot.substr(0, snapshot.size() - 1)}) {
        std::ofstream(file, std::ios::binary) << invalid;
        set_tuning_path(path);
        assert(!load_choice("old", 3));
        set_tuning_path("");
    }
    fs::resize_file(file, 4 * 1024 * 1024);
    set_tuning_path(path);
    import_tuning(snapshot);
    set_tuning_path(""); // switching stores commits the replacement
    set_tuning_path(path);
    assert(load_choice("old", 3) == 2);

    // A failed flush must not lose the pending update or replace a non-file.
    save_choice("pending", 1, 2);
    auto backup = file;
    backup += ".backup";
    fs::rename(file, backup);
    fs::create_directory(file);
    rejects<std::runtime_error>([] { flush_tuning(); });
    assert(fs::is_directory(file) && load_choice("pending", 2) == 1);
    fs::remove(file);
    fs::rename(backup, file);
    flush_tuning();
    set_tuning_path(path);
    assert(load_choice("pending", 2) == 1 && load_choice("old", 3) == 2);
}

void concurrent_threads(const std::string& path) {
    set_tuning_path(path);
    std::array<std::thread, 6> threads;
    for (std::size_t i = 0; i < threads.size(); ++i) {
        threads[i] = std::thread([i] {
            const auto key = std::to_string(i);
            for (std::size_t n = 0; n < 128; ++n) {
                save_choice(key, n % 3, 3);
                if (n == 64) flush_tuning();
                assert(load_choice(key, 3) == n % 3);
            }
        });
    }
    for (auto& thread : threads) thread.join();
    set_tuning_path(path);
    for (std::size_t i = 0; i < threads.size(); ++i) assert(load_choice(std::to_string(i), 3) == 1);
}

#ifdef _WIN32
std::intptr_t start(const char* program, const char* role) {
    return _spawnl(_P_NOWAIT, program, "slimcv", role, static_cast<const char*>(nullptr));
}
void finish(std::intptr_t child) {
    int code = -1;
    const auto result = _cwait(&code, child, _WAIT_CHILD);
    assert(result != -1 && code == 0);
}
#else
pid_t start(const char* program, const char* role) {
    const auto child = ::fork();
    if (child == 0) {
        ::execlp(program, "slimcv", role, static_cast<char*>(nullptr));
        ::_exit(127);
    }
    return child;
}
void finish(pid_t child) {
    int code = -1;
    const auto result = ::waitpid(child, &code, 0);
    assert(result == child && WIFEXITED(code) && WEXITSTATUS(code) == 0);
}

void fork_ownership(const fs::path& file) {
    set_tuning_path(utf8(file));
    for (bool writer : {false, true}) {
        save_choice("contested", 0, 2);
        int gate[2];
        if (::pipe(gate) != 0) throw std::runtime_error("cannot create fork gate");
        const auto child = ::fork();
        if (child == -1) throw std::runtime_error("cannot fork");
        if (child == 0) {
            ::close(gate[1]);
            char byte;
            if (::read(gate[0], &byte, 1) != 0) ::_exit(1);
            ::close(gate[0]);
            if (writer) {
                if (load_choice("contested", 2) != 1) ::_exit(2);
                save_choice("child", 2, 3);
                flush_tuning();
            }
            std::exit(0); // also exercise shutdown without any child cache access
        }
        ::close(gate[0]);
        save_choice("contested", 1, 2);
        flush_tuning();
        ::close(gate[1]); // release the child only after the new value is on disk
        finish(child);
        set_tuning_path(utf8(file));
        assert(load_choice("contested", 2) == 1);
        if (writer) assert(load_choice("child", 3) == 2);
    }
}

void directory_sync(const fs::path& dir) {
    fs::create_directory(dir);
    const auto file = dir / "cache";
    set_tuning_path(utf8(file));
    save_choice("pending", 1, 2);
    // Write + search permit renaming, but not opening the directory for sync.
    // Root and filesystems that ignore mode bits can still read the directory.
    fs::permissions(dir, fs::perms::owner_write | fs::perms::owner_exec);
    if (::access(dir.c_str(), R_OK) != 0) {
        rejects<std::runtime_error>([] { flush_tuning(); });
        assert(fs::exists(file));
        fs::remove(file);
    }
    fs::permissions(dir, fs::perms::owner_all);
    flush_tuning();
    set_tuning_path(utf8(file));
    assert(load_choice("pending", 2) == 1);
}
#endif

void environment_path(const fs::path& file) {
#ifdef _WIN32
    const auto result = _wputenv_s(L"SLIMCV_TUNING_PATH", file.c_str());
#else
    const auto result = ::setenv("SLIMCV_TUNING_PATH", file.c_str(), 1);
#endif
    assert(result == 0);
}

void concurrent_processes(const char* program, const fs::path& file) {
    environment_path(file.parent_path() / "missing" / "cache");
    finish(start(program, "unavailable"));
    environment_path(file);
    // The first writer sees a missing file and never requests a report
    // or an export. Its exit flush still has to sign a usable snapshot.
    finish(start(program, "seed"));
    set_tuning_path(utf8(file));
    assert(load_choice("seed", 2) == 1);
    save_choice("shared", 0, 2);
    flush_tuning();
    save_choice("parent", 2, 3);
    const auto a = start(program, "child-a");
    const auto b = start(program, "child-b");
    assert(a != -1 && b != -1);
    finish(a);
    finish(b);
    // Our stale snapshot must not overwrite a newer value from either child.
    flush_tuning();
    set_tuning_path(utf8(file));
    assert(load_choice("parent", 3) == 2 && load_choice("shared", 2) == 1);
    assert(load_choice("child-a", 2) == 1 && load_choice("child-b", 2) == 1);
}
} // namespace

int main(int argc, char** argv) {
    if (argc == 2) {
        if (std::string_view(argv[1]) == "seed") {
            save_choice("seed", 1, 2);
            return 0;
        }
        if (std::string_view(argv[1]) == "unavailable") {
            save_choice("local", 1, 2);
            if (load_choice("local", 2) != 1) return 2;
            rejects<std::runtime_error>([] { flush_tuning(); });
            set_tuning_path("");
            flush_tuning();
            return 0;
        }
        if (load_choice("seed", 2) != 1) return 1; // first use selects the environment path
        save_choice(argv[1], 1, 2);
        if (std::string_view(argv[1]) == "child-a") save_choice("shared", 1, 2); // flush at exit
        else flush_tuning();
        return 0;
    }
    snapshots();
    const auto dir = fs::temp_directory_path() /
        ("slimcv-tuning-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    if (!fs::create_directory(dir)) throw std::runtime_error("cannot create temporary directory");
    recovery(dir / "cache");
    concurrent_processes(argv[0], dir / "processes");
#ifndef _WIN32
    fork_ownership(dir / "fork");
    directory_sync(dir / "sync");
#endif
    concurrent_threads(utf8(dir / "threads"));
    set_tuning_path("");
    fs::remove_all(dir);
}
