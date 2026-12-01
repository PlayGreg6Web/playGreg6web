# Runtime unit tests under AddressSanitizer (Windows)

`tools/run_sanitizer_tests.py` covers the Linux (GCC, Docker) side. The Windows-only code (native executor,
Dawn glue, lazy commit, D3D12 exports) is checked with MSVC's ASan:

```
:: VS 2022 developer shell with the "C++ AddressSanitizer" component (it puts clang_rt.asan_dynamic-x86_64.dll on PATH)
cmake -S runtime -B <dir> -G Ninja -DCMAKE_BUILD_TYPE=RelWithDebInfo -DPLAYGTA6_ASAN=ON -DPLAYGTA6_NATIVE_EXECUTOR=ON
cmake --build <dir> -j 4
set ASAN_OPTIONS=detect_leaks=0:windows_hook_rtl_allocators=1
ctest --test-dir <dir> --output-on-failure --timeout 600 -j 2
set PG6_FORCE_WARP=1 && ctest --test-dir <dir> -R "test_native_exec_(warp_correctness|thread_budget)|test_native_executor"
```

`PLAYGTA6_ASAN=ON` adds `/fsanitize=address` to every target, forces `PLAYGTA6_MIMALLOC` off (mimalloc replaces
`operator new` / `delete`, so ASan could not see host heap errors) and defines `_DISABLE_VECTOR_ANNOTATION` /
`_DISABLE_STRING_ANNOTATION` / `_DISABLE_OPTIONAL_ANNOTATION` (the prebuilt Dawn libraries are not instrumented; MSVC refuses the mix otherwise).
`test_host_alloc*` (mimalloc) are not built in this configuration.

Notes:
- Dawn itself is the prebuilt release, so ASan sees our code and the allocations Dawn makes through `operator new`,
  not Dawn's internals.
- Leak detection is not available on MSVC ASan; `detect_leaks` is a no-op there.

Status (MSVC 14.51, RelWithDebInfo): the whole ctest set is clean (133 tests; `test_native_exec_gpu_stall` skips without a
GPU). The first run found two defects, both fixed: `reset_com_bridge()` freed a child COM object before the parent that
still released into it (now frees newest first), and `CompileCap` copied 3 padding bytes of a dead temporary
(`CompileCapSource` is now 32-bit, so the struct has no padding).
