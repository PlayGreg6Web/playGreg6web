// The native harness's global operator new / delete (every overload: sized, aligned, nothrow) on
// mimalloc. Linked into playgta6_boot only (runtime/CMakeLists.txt, playgta6_host_alloc), so every C++
// allocation of the runtime and of the statically linked Dawn uses it; malloc / free, the CRT DLLs' own
// allocations and the guest's memory stay as they are.
#include <mimalloc-new-delete.h>
