# BCPack texture decompression (DirectStorage)

The title loads many textures through DirectStorage requests whose options carry a **BcpackMode**
(`DSTORAGE_REQUEST_OPTIONS` bits 1-4; the title uses `0x20000e`, i.e. BC7 into physical pages).
BCPack is the console's lossless packing of BC block streams. The decoder lives in
`runtime/os/bcpack.{h,cpp}` and is used by the XCRDAPI queue in `runtime/os/xbox_scarlett_guest.cpp`.

| Mode | Format | Status |
|------|--------|--------|
| 1 | BC1 | decoded |
| 3 | BC3 | decoded |
| 4 | BC4 | decoded |
| 5 | BC5 | decoded |
| 7 | BC7 | decoded |
| 6 | BC6H | decoded |
| 2 | BC2 | not a BCPack format here: E_NOTIMPL (see below) |

Decoded blocks go to the request's destination, whether that is a contiguous buffer or the
physical-page array of `DestinationIsPhysicalPages` (bit 21). When zlib (bit 0) is also set, the
source is inflated first into `uncompressed_size` bytes (the intermediate size), then unpacked
into `destination_size` bytes.

## The format tables are user-supplied. We do not ship them.

The decoder needs the format's constant tables: rANS models, lane layouts, index rank tables, BC7
control words and per-format dictionaries. These tables have no public, documented source.
Because of that:

- They are **never committed** to this repository, in any form (binary, generated source,
  test fixtures).
- **No tool in this repository creates them** from game files, SDKs, or anything else.
- You provide them as a file at run time:

  ```
  playgta6_boot ... --bcpack-tables <file>
  # or
  PLAYGTA6_BCPACK_TABLES=<file> playgta6_boot ...
  ```

  If `--bcpack-tables` names a bad file, the harness stops with exit code 64. A bad
  `PLAYGTA6_BCPACK_TABLES` file only prints a warning.

Without tables, BCPack requests keep failing truthfully with `E_NOTIMPL`. The log line says how
to supply the tables. If the tables lack a format, requests for that format fail the same way.
A stream that does not decode fails with `ERROR_INVALID_DATA`.

The boot report counters `dstorage_bcpack_requests` (all BCPack requests) and
`dstorage_bcpack_decoded` (those unpacked) show how many requests the tables cover.

Keep the file outside the repository (for example under `local-data/`). `.gitignore` also
ignores `*.pg6bcpak`.

## How to enable

You need one file that you supply: a table file in the format below. Nothing in this repository creates
or contains it.

1. Put the file outside the repository, e.g. `local-data\bcpack.pg6bcpak` (`*.pg6bcpak` is git-ignored;
   the name is only a convention, any name works).
2. Check its layout (reads the header, directory and section sizes only; prints no table contents):

   ```
   python tools/check_bcpack_tables.py local-data\bcpack.pg6bcpak
   ```

   Expected: `layout ok` and the formats the sections cover. The sizes it enforces: the file starts with
   `PG6BCPAK` and version `1`; `MODL` is 2304 bytes, `RANK` 704, `BC7C` 1024, `DIC1` 5610, `DIC3` 10200,
   `DIC4` 4590, `DIC5` 9180, `DIC6` 14790, `DIC7` 29580, `LANE` `4 + 20 × count`. `MODL` and `LANE` are
   required; a format is only decoded if its sections are present (see "Section directory").
3. Start the game with the file, one of:

   ```powershell
   .\tools\play_native.ps1 -BcpackTables local-data\bcpack.pg6bcpak
   # or once: setx PLAYGTA6_BCPACK_TABLES C:\path\to\bcpack.pg6bcpak   (then a new PowerShell window)
   # or directly: playgta6_boot ... --bcpack-tables <file>
   ```

   `play_native.ps1` stops before building or booting if the file is missing or fails the layout check.
4. Look at the startup log, one line, from the harness:

   | Log line | Meaning |
   |----------|---------|
   | `[harness] BCPack tables: loaded from <file> (formats: BC1, BC3, BC4, BC5, BC6H, BC7)` | on; BCPack requests of those formats are decoded |
   | `[harness] BCPack tables: none loaded, BCPack texture requests fail E_NOTIMPL (...)` | off: no file given |
   | `[harness] error: BCPack tables not loaded: <reason>` | `--bcpack-tables` named a bad file; exit code 64 |
   | `[harness] warning: BCPack tables not loaded: <reason>` | the same for a bad `PLAYGTA6_BCPACK_TABLES` file; the run goes on without tables |

   After the run, `dstorage_bcpack_decoded` in the boot report should rise toward `dstorage_bcpack_requests`,
   and the `XCRDAPI: ... no BCPack tables are loaded` line is gone. Requests that fail with
   `ERROR_INVALID_DATA` mean the stream did not decode with your tables.

### Browser build (Wasm64)

The browser build loads a user-supplied table file the same way — the repository never ships one, and
booting without one continues normally with BCPack requests failing truthfully with `E_NOTIMPL`:

1. Place your own table file under the git-ignored `local-data/` folder as
   `local-data/bcpack.pg6bcpak` (served at `/data/bcpack.pg6bcpak` by `server/serve_local.py`; no
   `data-manifest.json` entry is needed).
2. On startup, the Wasm64 runtime automatically probes `/data/bcpack.pg6bcpak` over HTTPFS (capped
   at 4 MiB). You can also pick a different file or disable probing:
   - URL query parameter: `?bcpackTables=/data/<file>.pg6bcpak` (or `?bcpackTables=0` to disable).
   - `boot/boot-options.json`: `"bcpack_tables": "/data/<file>.pg6bcpak"` (or `""` / `false` to disable).
3. Check the browser log and runtime diagnostics (`dstorage.bcpack_tables_loaded`,
   `dstorage.bcpack_formats`, `dstorage.bcpack_decoded` / `dstorage.bcpack_requests`):
   - `[wasm_boot] BCPack tables: loaded from <path> (formats: ...)` — active.
   - `[wasm_boot] BCPack tables: none loaded, ...` — no file found or probing disabled; boot continues.
   - `[wasm_boot] warning: BCPack tables not loaded: <reason>` — file present but invalid or corrupt;
     tables remain unloaded and boot continues.

## Table file format (version 1)

All integers are little-endian. There is no padding.

### Header (16 bytes)

| Offset | Type | Value |
|--------|------|-------|
| 0 | `char[8]` | magic `PG6BCPAK` |
| 8 | `u32` | file version, `1` |
| 12 | `u32` | section count `N` |

### Section directory

The directory follows the header: `N` entries of 16 bytes each.

| Offset | Type | Meaning |
|--------|------|---------|
| 0 | `char[4]` | tag, e.g. `MODL` |
| 4 | `u32` | section version, `1` |
| 8 | `u32` | offset of the payload from the start of the file |
| 12 | `u32` | payload size in bytes |

The loader handles tags like this:
- Unknown tags are ignored, so later versions can add sections.
- A known tag with another version, a duplicate tag, or a payload past the end of the file makes
  the file invalid.
- `MODL` and `LANE` are required.
- A format is decoded only if it has a `LANE` entry and every section it uses:
  - BC1, BC3, BC4 and BC5 need `RANK` and their own `DICn`.
  - BC6H needs `DIC6` (no `RANK`, no `BC7C`).
  - BC7 needs `BC7C` and `DIC7`.

### `MODL`: rANS models (2304 bytes)

The section holds 128 models × 9 `u16` bucket frequencies.

Model `m` belongs to group `g = m / 16` and uses buckets `0 .. g+1`. Buckets past those are
ignored.
- **Bucket 0** holds symbol 0. Slot 0 is never coded, so a bucket-0 frequency of `f0` gives
  symbol 0 the slots `1 .. f0-1`.
- **Bucket `b ≥ 1`** holds the `2^(b-1)` symbols from `2^(b-1)` to `2^b - 1`. Each of them has the
  bucket's frequency, and they are laid out one after another.
- The slots of a model must add up to exactly 65536, and every used bucket must be non-zero.

### `LANE`: lane layouts (4 + 20 × count bytes)

The section starts with a `u32 count`, followed by `count` entries:

| Offset | Type | Meaning |
|--------|------|---------|
| 0 | `u8` | BC format (1, 3, 4, 5, 6, 7; other formats are ignored) |
| 1 | `u8` | lane count (1-16) |
| 2 | `u8` | symbols per lane per block (1 or 2) |
| 3 | `u8` | reserved, 0 |
| 4 | `u8[16]` | width of each lane (3-7); unused entries 0 |

- `lanes × symbols per block` must equal the format's record length: BC1 12, BC3 24, BC4 12,
  BC5 24, BC6H 32, BC7 32.
- Lane `j` contributes the record symbols `j × per .. j × per + per - 1` of every block.
- A fragment header byte `h` on a lane of width `w` selects model `(w - (h >> 6)) × 16 + (h & 15)`.

### `RANK`: index rank tables (704 bytes)

The tables follow each other in this order:

| Bytes | Table | Entry |
|-------|-------|-------|
| 256 | BC1 | four 2-bit index residuals of a 2×2 quad: bits 0-1 top-left, 2-3 top-right, 4-5 bottom-left, 6-7 bottom-right |
| 64 | BC3 alpha | two 3-bit residuals of neighbouring pixels: bits 0-2 the first, bits 4-6 the second (looked up by symbol & 63) |
| 256 | BC3 colour | as BC1 |
| 64 | BC4 | as BC3 alpha |
| 64 | BC5 | as BC3 alpha |

### `BC7C`: BC7 control words (1024 bytes)

The section holds 512 `u16` words, indexed by `(s31 & 15) << 5 | (s30 & 31)` from the block
record's last two symbols.

Each word packs these fields:
- bits 0-2: BC7 mode;
- bits 3-4: rotation;
- bit 5: index selection;
- bits 6-7: subset count;
- bits 8-13: partition.

A word of 0 marks an unused code. A block that uses it, or one whose subset count does not match
its mode, is corrupt.

### `DIC1`, `DIC3`, `DIC4`, `DIC5`: plain-format dictionaries

Each section holds 255 entries. Each entry gives the endpoints, then the index values:
- Endpoints are in field units. Colour endpoints are R0 G0 B0 R1 G1 B1 at 5/6/5 bits. Alpha (BC4)
  endpoints are bytes whose top bit is flipped relative to the bytes in the BC block.
- Index values are positions along the endpoint line (0 = first endpoint, maximum = second), not
  BC index codes.

| Tag | Entry | Layout |
|-----|-------|--------|
| `DIC1` | 22 bytes | 6 colour endpoints, 16 two-bit positions |
| `DIC3` | 40 bytes | 6 colour endpoints, 2 alpha endpoints; 16 three-bit alpha positions, then 16 two-bit colour positions |
| `DIC4` | 18 bytes | 2 endpoints, 16 three-bit positions |
| `DIC5` | 36 bytes | 4 endpoints (red pair, green pair), 32 three-bit positions (red block, then green block) |

A block `i` that names reference `r > i` uses dictionary entry `r - i - 1`.

### `DIC6`: BC6H dictionary (255 × 58 bytes)

Each entry holds these fields:
- `u8` mode of the endpoint half (ignored).
- `4 × 3 u16` endpoints, R G B of endpoints 0 to 3. Each value is left-aligned to 16 bits at its
  stored precision, with the top bit flipped (a field `f` at `n` bits is `(f << (16 - n)) ^ 0x8000`).
- `u8` BC6H mode (0-14) of the index half. It sets the precision of the index values.
- `16 × i16` index values, signed at the index bits (3 for modes 1-10, 4 for modes 11-14): the stored
  index minus half the range.

A BC6H record has 32 symbols (16 lanes × 2). The mode is symbol 30 plus one (1-14, else the block
is corrupt) and the partition is symbol 31. A one-subset mode (11-14) leaves endpoints 2 and 3 as
endpoint 0 re-expressed at the delta precision and endpoint 1, for later blocks to predict from.
Modes 13 and 14 write the high base bits lowest first.

### BC2

BC2 is not decoded: no known BCPack encoding exists for it (the format covers BC1, BC3, BC4, BC5,
BC6H and BC7). Requests for it fail with E_NOTIMPL.

### `DIC7`: BC7 dictionary (255 × 116 bytes)

Each entry holds these fields:
- `u16` control word (as in `BC7C`).
- `3 × 8 u16` endpoint rows, one per subset: R0 R1 G0 G1 B0 B1 A0 A1.
  - Each value is left-aligned to 16 bits at its stored precision.
  - The p-bit is kept as red's lowest bit.
  - A rotation swaps alpha with the rotated channel.
- `u8[2]` index bits of the primary and secondary index sets.
- `2 × 16 i16` index values, signed at their index bits.

## Provenance

The decoder logic was written for this repository from a description of the format:
- The stream has 12 or 16 interleaved rANS lanes, 128 static models and a fixed byte schedule.
- Each block is coded against two back references (the last 256 blocks, or a dictionary).
- The decoded symbols are the residuals of endpoints and indices.

We worked out that description by reading VIctory's GPL-3.0 decoder. We copied no code, constants
or tables from it.

The only tables in the source come from the public BC6H and BC7 specifications: mode bit counts,
header layouts and anchor indices. The anchor indices are as published in Microsoft's MIT-licensed DirectXTex.

Tests (`tests/test_bcpack.cpp`, and the DirectStorage cases in
`tests/test_xbox_scarlett_guest.cpp`) use only synthetic tables and streams from a test-only
encoder (`tests/bcpack_synthetic.h`). The decoder has **not** been checked against real data in
this repository. A user with real tables can check it locally by booting with `--bcpack-tables` and
comparing `dstorage_bcpack_decoded` and the resulting textures.
