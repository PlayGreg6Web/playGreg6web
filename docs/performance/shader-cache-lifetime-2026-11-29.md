# Synthetic shader cache lifetime, 2026-11-29

Upstream merged the same invalidation in #2443 after the original experiment.
On current main this fixture is a regression check; the comparison below is
historical and does not claim an additional improvement over current main.

`WgslPackCache.getStats()` saves references to the packs it inspected. On the
baseline, replacing a named pack or clearing the cache leaves the old telemetry
snapshot reachable until the next `getStats()` call. In a buffer-backed pack,
this can keep the old backing bytes reachable. Invalidating the snapshot at
replacement and clear removes those references without affecting live pack
ownership or shader sources.

## Measurements

One baseline run at `e036c3ac3dc1a7d546782b2cc0faf12d805006db` and one
candidate run used the same original synthetic fixture sequentially on macOS
27.0, Apple M5/Metal, Chrome 158.0.8127.89, in a classic worker with a real
WebGPU device. The fixture instantiates the production `WgpuCommandProcessor`
with a production ES-module `WgslPackCache`, `ResourceTable`, and a staging pool using its default profile. It uses the processor's pack-loading method; it does not exercise
browser boot or the normal worker initialization messages.

| Metric | Before | After | Change |
| --- | ---: | ---: | ---: |
| Old pack bytes referenced by telemetry after replacement | 8,388,820 B | 0 B | −8,388,820 B (−100%) |
| Pack bytes referenced by telemetry after clear | 207 B | 0 B | −207 B (−100%) |
| 2,097,152 B staged GPU upload: byte mismatches | 0 | 0 | 0 |
| Staging pool peak allocated | 4,194,304 B | 4,194,304 B | 0 B |
| Resource-table live buffer bytes after destruction | 0 B | 0 B | 0 B |

GPU compute readback was `[3,4,5,6]` before pack replacement and `[5,6,7,8]`
after it in both runs. The upload used two 1 MiB chunks; after completion the
pool reported 4 MiB allocated/in-flight and a 64 MiB ceiling, while the
resource-table peak was 2 MiB. Both runs reported no scoped GPU validation error
or device loss. The cache's first pack was 8,388,820 bytes and the replacement
207 bytes. The full pack sizes above describe objects still directly referenced
by stale telemetry, not measured heap reclamation. Caller-held pack references
remain valid by design. A later telemetry poll also releases the stale snapshot
on the baseline.

Run the identical fixture against each checkout from the candidate checkout.
The historical baseline deliberately exits nonzero because it retains old pack
references; its JSON output still records the observed values. The candidate
must exit zero, with both replacement and clear reference counts and bytes at
zero, in addition to passing the GPU output checks.

```sh
node tools/browser_perf/check_shader_cache_lifetime.cjs /path/to/baseline /path/to/chrome > baseline.json
node tools/browser_perf/check_shader_cache_lifetime.cjs /path/to/candidate /path/to/chrome > candidate.json
node --test tests/test_wgsl_pack_loader.mjs tests/test_shader_cache_lifetime_probe.mjs
```

These are deterministic reference and correctness counts, not a timing
benchmark. No game data was used. Actual browser process RSS, JavaScript garbage
collection timing, GPU driver memory, Wasm linear memory growth, and game
performance are not measured by this fixture. GPU resource counters are
application accounting rather than driver allocation measurements.
