#pragma once

#include <cstdint>
#include <cstdlib>
#include <string>

#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <psapi.h>
#include <malloc.h>
#else
#include <fcntl.h>
#include <unistd.h>
#include <fstream>
#if defined(__APPLE__)
#include <mach/mach.h>
#endif
#endif

namespace usuzumi {

// Cross-platform aligned allocation (Linux / macOS / Windows)
inline void * portable_aligned_alloc(size_t alignment, size_t size) {
    size_t sz = ((size + alignment - 1) / alignment) * alignment;
#if defined(_WIN32)
    return _aligned_malloc(sz, alignment);
#else
    void * ptr = nullptr;
    if (posix_memalign(&ptr, alignment, sz) != 0) return nullptr;
    return ptr;
#endif
}

inline void portable_aligned_free(void * ptr) {
    if (!ptr) return;
#if defined(_WIN32)
    _aligned_free(ptr);
#else
    std::free(ptr);
#endif
}

// Cross-platform thread-safe positional file reader (zero mmap!)
// Uses POSIX pread on Linux/macOS and lockless OVERLAPPED ReadFile on Windows.
class DirectFileReader {
public:
    DirectFileReader() = default;
    ~DirectFileReader() { close(); }

    DirectFileReader(const DirectFileReader &) = delete;
    DirectFileReader & operator=(const DirectFileReader &) = delete;

    bool open(const std::string & path, bool no_os_cache = false) {
        close();
        no_os_cache_ = no_os_cache;
#if defined(_WIN32)
        DWORD flags = FILE_ATTRIBUTE_NORMAL | FILE_FLAG_RANDOM_ACCESS;
        handle_ = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, flags, nullptr);
        return handle_ != INVALID_HANDLE_VALUE;
#else
        fd_ = ::open(path.c_str(), O_RDONLY);
        if (fd_ < 0) return false;
#if defined(__APPLE__)
        if (no_os_cache_) {
            ::fcntl(fd_, F_NOCACHE, 1);
        }
#endif
        return true;
#endif
    }

    void close() {
#if defined(_WIN32)
        if (handle_ != INVALID_HANDLE_VALUE) {
            CloseHandle(handle_);
            handle_ = INVALID_HANDLE_VALUE;
        }
#else
        if (fd_ >= 0) {
            ::close(fd_);
            fd_ = -1;
        }
#endif
    }

    bool is_open() const {
#if defined(_WIN32)
        return handle_ != INVALID_HANDLE_VALUE;
#else
        return fd_ >= 0;
#endif
    }

    bool pread_exact(void * dst, size_t nbytes, uint64_t offset, bool drop_pagecache = false) const {
        uint8_t * ptr = static_cast<uint8_t *>(dst);
        size_t done = 0;
#if defined(_WIN32)
        while (done < nbytes) {
            OVERLAPPED ov = {};
            uint64_t cur = offset + done;
            ov.Offset     = (DWORD)(cur & 0xFFFFFFFFull);
            ov.OffsetHigh = (DWORD)(cur >> 32);
            DWORD to_read = (DWORD)(nbytes - done > 0x7FFFFFFFu ? 0x7FFFFFFFu : (nbytes - done));
            DWORD got = 0;
            if (!ReadFile(handle_, ptr + done, to_read, &got, &ov) || got == 0) {
                return false;
            }
            done += (size_t) got;
        }
        (void) drop_pagecache;
        return true;
#else
        while (done < nbytes) {
            ssize_t n = ::pread(fd_, ptr + done, nbytes - done, (off_t)(offset + done));
            if (n <= 0) return false;
            done += (size_t) n;
        }
#if defined(__linux__)
        if (drop_pagecache) {
            ::posix_fadvise(fd_, (off_t) offset, (off_t) nbytes, POSIX_FADV_DONTNEED);
        }
#else
        (void) drop_pagecache;
#endif
        return true;
#endif
    }

    int native_fd() const {
#if defined(_WIN32)
        return -1;
#else
        return fd_;
#endif
    }

private:
    bool no_os_cache_ = false;
#if defined(_WIN32)
    HANDLE handle_ = INVALID_HANDLE_VALUE;
#else
    int fd_ = -1;
#endif
};

// Cross-platform host RSS / Peak RSS reporting (MiB)
inline double portable_peak_rss_mib() {
#if defined(_WIN32)
    PROCESS_MEMORY_COUNTERS pmc = {};
    if (GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof(pmc))) {
        return (double) pmc.PeakWorkingSetSize / (1024.0 * 1024.0);
    }
    return 0.0;
#elif defined(__APPLE__)
    struct rusage ru = {};
    if (getrusage(RUSAGE_SELF, &ru) == 0) {
        return (double) ru.ru_maxrss / (1024.0 * 1024.0);
    }
    return 0.0;
#else
    std::ifstream f("/proc/self/status");
    std::string line;
    while (std::getline(f, line)) {
        if (line.rfind("VmHWM:", 0) == 0) {
            long kb = 0;
            std::sscanf(line.c_str() + 6, "%ld", &kb);
            return (double) kb / 1024.0;
        }
    }
    return 0.0;
#endif
}

inline double portable_curr_rss_mib() {
#if defined(_WIN32)
    PROCESS_MEMORY_COUNTERS pmc = {};
    if (GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof(pmc))) {
        return (double) pmc.WorkingSetSize / (1024.0 * 1024.0);
    }
    return 0.0;
#elif defined(__APPLE__)
    mach_task_basic_info info = {};
    mach_msg_type_number_t count = MACH_TASK_BASIC_INFO_COUNT;
    if (task_info(mach_task_self(), MACH_TASK_BASIC_INFO, (task_info_t) &info, &count) == KERN_SUCCESS) {
        return (double) info.resident_size / (1024.0 * 1024.0);
    }
    return 0.0;
#else
    std::ifstream f("/proc/self/status");
    std::string line;
    while (std::getline(f, line)) {
        if (line.rfind("VmRSS:", 0) == 0) {
            long kb = 0;
            std::sscanf(line.c_str() + 6, "%ld", &kb);
            return (double) kb / 1024.0;
        }
    }
    return 0.0;
#endif
}

} // namespace usuzumi
