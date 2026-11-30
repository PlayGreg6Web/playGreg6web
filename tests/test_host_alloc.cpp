// playgta6_host_alloc: operator new / delete of a binary linking it allocate from mimalloc.
#include <mimalloc.h>

#include <cstdint>
#include <cstdio>
#include <memory>
#include <new>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

int g_failures = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++g_failures;
    }
}

struct alignas(256) Wide {
    unsigned char bytes[256];
};

}  // namespace

int main() {
    int* one = new int(7);
    check(mi_is_in_heap_region(one), "new int is a mimalloc block");
    delete one;

    auto* many = new double[1000];
    check(mi_is_in_heap_region(many), "new[] is a mimalloc block");
    delete[] many;

    auto* wide = new Wide;
    check(mi_is_in_heap_region(wide), "aligned new is a mimalloc block");
    check(reinterpret_cast<uintptr_t>(wide) % alignof(Wide) == 0, "aligned new honours the alignment");
    delete wide;

    int* nothrow = new (std::nothrow) int(3);
    check(nothrow != nullptr && mi_is_in_heap_region(nothrow), "nothrow new is a mimalloc block");
    delete nothrow;

    // Standard containers (what the executor and Dawn allocate through) grow and free through it too.
    std::vector<int> v;
    for (int i = 0; i < 100000; ++i) v.push_back(i);
    check(mi_is_in_heap_region(v.data()), "std::vector storage is a mimalloc block");
    std::unordered_map<int, std::string> m;
    for (int i = 0; i < 1000; ++i) m.emplace(i, std::string(64, 'x'));
    check(mi_is_in_heap_region(m.at(500).data()), "std::string storage is a mimalloc block");
    auto shared = std::make_shared<std::vector<int>>(4096, 1);
    check(mi_is_in_heap_region(shared.get()), "make_shared storage is a mimalloc block");

    if (g_failures == 0) std::printf("test_host_alloc: ok\n");
    return g_failures == 0 ? 0 : 1;
}
