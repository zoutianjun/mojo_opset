// Precision test adapter for a container with a 32 GiB RAM limit.
// Only large CPU tensor allocations use temporary file-backed mappings.
#define _GNU_SOURCE 1
#include <cstddef>
#include <cstdlib>
#include <dlfcn.h>
#include <fcntl.h>
#include <mutex>
#include <new>
#include <sys/mman.h>
#include <unistd.h>

namespace {
constexpr size_t large_allocation = size_t{4} << 30;
struct Mapping {
    void *address;
    size_t size;
};
Mapping mappings[32]{};
std::mutex mappings_lock;
}

namespace c10 {
void *alloc_cpu(size_t bytes) {
    static auto native_alloc = reinterpret_cast<void *(*)(size_t)>(
        dlsym(RTLD_NEXT, "_ZN3c109alloc_cpuEm"));
    const char *directory = std::getenv("COMPRESSOR_TEST_SCRATCH");
    if (bytes < large_allocation || !directory) {
        return native_alloc(bytes);
    }

    int fd = open(directory, O_TMPFILE | O_RDWR | O_CLOEXEC, 0600);
    if (fd < 0) {
        throw std::bad_alloc();
    }
    if (ftruncate(fd, bytes) != 0) {
        close(fd);
        throw std::bad_alloc();
    }
    void *address = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    close(fd);
    if (address == MAP_FAILED) {
        throw std::bad_alloc();
    }

    std::lock_guard<std::mutex> lock(mappings_lock);
    for (auto &entry : mappings) {
        if (!entry.address) {
            entry = {address, bytes};
            return address;
        }
    }
    munmap(address, bytes);
    throw std::bad_alloc();
}

void free_cpu(void *address) {
    if (!address) {
        return;
    }
    {
        std::lock_guard<std::mutex> lock(mappings_lock);
        for (auto &entry : mappings) {
            if (entry.address == address) {
                munmap(address, entry.size);
                entry = {nullptr, 0};
                return;
            }
        }
    }
    static auto native_free = reinterpret_cast<void (*)(void *)>(
        dlsym(RTLD_NEXT, "_ZN3c108free_cpuEPv"));
    native_free(address);
}
}

// The 950PR driver rejects the original test's single 8 GiB D2H transfer.
// Preserve the whole copy by staging fixed-size slices in ordinary host memory.
#include <acl/acl_rt.h>
#include <cstdio>
#include <cstring>
#include <algorithm>
#include <memory>

extern "C" aclError aclrtMemcpy(void *dst, size_t dst_bytes, const void *src, size_t bytes, aclrtMemcpyKind kind) {
    using Copy = aclError (*)(void *, size_t, const void *, size_t, aclrtMemcpyKind);
    static auto native_copy = [] {
        void *symbol = dlsym(RTLD_NEXT, "aclrtMemcpy");
        if (!symbol) {
            void *library = dlopen("libascendcl.so", RTLD_LAZY | RTLD_LOCAL);
            if (library) {
                symbol = dlsym(library, "aclrtMemcpy");
            }
        }
        if (!symbol) {
            std::abort();
        }
        return reinterpret_cast<Copy>(symbol);
    }();
    constexpr size_t stage_bytes = size_t{128} << 20;
    if (kind != ACL_MEMCPY_DEVICE_TO_HOST || bytes < large_allocation || dst_bytes < bytes) {
        return native_copy(dst, dst_bytes, src, bytes, kind);
    }
    std::unique_ptr<void, decltype(&std::free)> staging(std::malloc(stage_bytes), std::free);
    if (!staging) {
        throw std::bad_alloc();
    }
    auto *out = static_cast<unsigned char *>(dst);
    auto *in = static_cast<const unsigned char *>(src);
    for (size_t offset = 0; offset < bytes; offset += stage_bytes) {
        size_t count = std::min(stage_bytes, bytes - offset);
        aclError result = native_copy(staging.get(), stage_bytes, in + offset, count, kind);
        if (result != ACL_SUCCESS) {
            return result;
        }
        std::memcpy(out + offset, staging.get(), count);
    }
    std::fprintf(stderr, "Test adapter copied %zu device bytes to host in chunks of up to %zu bytes.\n", bytes, stage_bytes);
    return ACL_SUCCESS;
}
