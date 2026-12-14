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
