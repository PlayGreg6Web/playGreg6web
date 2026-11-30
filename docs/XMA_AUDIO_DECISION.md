# XMA audio (music and ambience): decision needed

Status: **owner decision pending. Agents implement none of the options below.** Written to be decided in five
minutes. No game bytes, tables or third-party codec code are quoted here. This is a summary of obligations, not
legal advice.

## The decision

How should the runtime get a real decoder for the game's XMA2 audio, if at all?

| | Option | One line |
|---|---|---|
| a | Optional external decoder library, loaded at run time | You bring a DLL; the repo ships nothing (**recommended**, below) |
| b | User-supplied codebook tables file | Like `--bcpack-tables`; we still write a whole new decoder |
| c | Clean-room from public documentation | No public source with the needed data is known to me |
| d | Keep silence | No work, no music |

Two policy questions sit under it, whichever option is picked:
1. Which licences may a user-supplied library have (LGPL builds only, or anything)?
2. Does the BCPack precedent apply, i.e. may an agent *read* a GPL/LGPL decoder to write a description and then write
   original code from that description, copying nothing? ([BCPACK.md](BCPACK.md) provenance did exactly that.)

## 1. Current state

- **Music and ambience are silent.** Latest long boot recorded on #1754: **634,717 XMA frames walked, 0 decoded,
  0 bad**, 350 contexts with valid input. The packet and frame walk is correct; only the audio decode fails.
  Boot report counters: `xma_frames`, `xma_frames_decoded`, `xma_bad_frames` (`runtime/os/audio_report.h`).
- **Code.** `runtime/os/xma_decoder.{h,cpp}`:
  - the walker (`read_frame`, `first_frame_from`, `continue_frame`, `pump`) works;
  - the plug-in point already exists: `FrameDecoder` (`xma_decoder.h`) takes one frame's bits and returns 512
    samples per channel; `enable(ctx, voice, decoder)` takes any implementation;
  - `AcpHal` enables every voice with `nullptr`, which selects the in-repo `WmaProDecoder`
    (`acp_hal_guest.cpp`, `xma_decoder.cpp`: class at ~758, `make_wmapro_decoder` ~1447).
- **Why it fails.** The scale-factor, quant-step and spectral codes (`decode_sf_delta`, `decode_quant_step`,
  `decode_spectral_coeffs`) are not the WMA Pro codebooks. They were invented and only match the encoder inside
  `tests/test_xma_decoder.cpp`, so tests round-trip and real frames are rejected (finding on #1754).
- **Probably more than codebooks.** The frame and subframe syntax around the codes (header fields, subframe split,
  channel transform, window/overlap) was also written without a reference. I have not verified it against real data
  and cannot in this repo. Treat any "write our own decoder" option as a rewrite checked against ground truth, not a
  table swap.
- **Real codebooks.** They exist publicly only inside LGPL sources (FFmpeg's WMA Pro decoder). The repo rules forbid
  copying them, and `tests/` cannot prove a decoder correct without real streams.
- **How Opus does it (not the same as option a).** Opus is statically linked: `runtime/CMakeLists.txt` fetches
  libopus 1.5.2 (BSD-3) at configure time (`PLAYGTA6_OPUS`, default ON, defines `PLAYGTA6_HAVE_OPUS`; wrapper
  `runtime/os/xapu_opus.{h,cpp}`). Nothing there is user-supplied or loaded at run time. Option (a) is a new
  mechanism, closer to how BCPack tables are supplied (`--bcpack-tables`, env var, layout checker, native only).

## 2. Options

### (a) Optional external decoder, loaded at run time

- **What it takes.** A tiny C ABI of our own (create, reset, decode one frame or packet, destroy), a host loader
  (`--xma-decoder <dll>` / `PLAYGTA6_XMA_DECODER`, `LoadLibrary`), and a `FrameDecoder` wrapper. The user supplies
  a DLL that implements that ABI. A library such as FFmpeg's libavcodec has an XMA2 decoder but does not export our
  ABI, so a small adapter DLL is needed (our own code calling the library's public API; it can live outside this repo).
  Windows' built-in WMA decoder is unlikely to accept XMA2 framing (unverified).
- **Licence in plain words.** Nothing from the decoder enters the repo or our binaries. If the user brings the DLL,
  we distribute none of it and their use is under that library's licence. If **we** ship or host a copy (an installer,
  a bundled binary, a download we mirror), we take on that licence's duties: for LGPL, ship the licence text and
  source (or a written offer), and keep the library replaceable, which a separate DLL is. A GPL-built library would
  carry stronger terms, so say LGPL builds only. WMA/XMA are Microsoft codecs; I did not check patent or licensing
  terms for decoding, another reason for us to ship nothing.
- **Effort.** Loader, ABI, wrapper, report counters, docs: about 2 to 4 days. The adapter DLL: about 1 to 2 days;
  it must wrap lone frames in XMA2 packets because such libraries decode whole packets, and keep per-voice
  overlap state (350 voices = 350 instances).
- **Risk.** Medium. It is not proven that an existing library decodes these exact streams; a one-day spike with
  real data on the owner's machine settles that before any repo work. Windows native only: a browser build cannot load
  a DLL, so the browser stays silent. Speed is not a concern.
- **Result.** Music for users who bring a DLL; silence for everyone else.

### (b) User-supplied codebook tables file

- **What it takes.** A file format (`PG6XMATB`, like `PG6BCPAK`), a loader, `--xma-tables`, a checker script
  (`tools/check_xma_tables.py`: header, section sizes, and for each Huffman table that it is a complete prefix code),
  and then a rewrite of the decoder (syntax and DSP) to use the tables. No tables in the repo, no tool to make them.
- **Licence in plain words.** The repo carries no LGPL data as long as we never host or generate the file. The table
  data would still originate in LGPL source, so whoever produces and passes on the file takes on that licence's terms.
  Whether an agent may read that source to write our own decoder is question 2 above.
- **Effort.** Large: roughly 3 to 6 weeks for a decoder that is bit-exact. About ten VLC tables plus band tables.
- **Risk.** High. No ground truth in CI (tests would again be self-made), so every check needs real streams on the
  owner's machine. A wrong sign or window shape gives noise instead of silence. You still need to obtain the tables,
  and the user-facing steps to do that are awkward.
- **Result.** Music for users who bring the file, in every build including the browser.

### (c) Clean-room from public documentation

- **Honest answer: no usable public source is known to me.** There is no public bitstream specification for WMA Pro
  that I know of, and I have not found one listing the Huffman codes. Community notes cover the XMA2 packet layout
  (which we already walk correctly) and older WMA versions, not the WMA Pro codes. I did not run a web search for
  this brief, so treat "none known" as unverified. Huffman codes are data, not something an algorithm yields;
  they cannot be derived from the format description. Without a source for them, (c) turns into (b).
- **Effort / risk.** Unbounded and very high. Not recommended unless someone finds a public specification that
  contains the tables.

### (d) Keep silence

- **What it takes.** Nothing. Voices still consume input, loop and fill their rings, so the title keeps running.
- **Licence.** None.
- **Cost.** No music or ambience, ever. Optional tidy-up: make the default the silence decoder
  (`make_silence_decoder`) so we stop running a decoder that cannot succeed; keep or delete the invented one.
- **Effort / risk.** Under an hour; no risk.

## 3. Recommendation

**Recommended: (a), staged, with (d) as the behaviour when no DLL is given.**

- It is the only option that keeps the repo free of third-party codec data and code, as the rules require, with a
  bounded effort.
- It can be proven or killed cheaply: the one-day spike decides whether (a) works before any repo work.
- It matches the existing pattern of user-supplied data with a clear "off" state and visible counters.
- If the spike shows no library decodes these streams, fall back to (d). (b) is only worth starting if question 2 is
  answered yes and someone wants a multi-week decoder rewrite. (c) has no known path.

## 4. Exact next steps

**All options, first (cheap, local, owner's machine):** boot once with real data and read `xma_frames`,
`xma_frames_decoded`, `xma_bad_frames` to confirm the 0-decoded picture still holds on current main.

**(a)**
1. Spike (owner machine, nothing committed): feed one captured frame set to a library of your choice; record frames
   decoded vs rejected and which framing it needs.
2. Answer licence question 1 (LGPL-only builds recommended). Write it into `docs/HARD_STOPS.md`.
3. PR 1, ABI only: a header in `runtime/os/` plus a fake test DLL (synthetic output, no game bytes) and tests that
   the loader reports a clear error for a missing, bad or wrong-version DLL.
4. PR 2, host: `--xma-decoder` / `PLAYGTA6_XMA_DECODER`, a `FrameDecoder` wrapper, startup line like the BCPack one,
   a `play_native.ps1 -XmaDecoder` flag, docs on how to supply the DLL, default stays silence.
5. Adapter DLL as its own project (not in this repo), then re-run and compare the counters.

**(b)**
1. Answer licence question 2 in writing.
2. PR 1: file format doc, loader, `tools/check_xma_tables.py`, tests with synthetic tables.
3. PR 2..n: decoder rewrite behind the loader, verified locally against real data; counters as in (a).
4. Keep every table file out of git (`.gitignore` the extension, as for `*.pg6bcpak`).

**(c)**
1. Someone searches for a public specification that includes the codes and reports it on #1754. If none turns up,
   close (c) and pick another option.

**(d)**
1. Optional PR: default `AcpHal` voices to `make_silence_decoder`, keep the walker and its tests, document in
   `STATUS.md` that XMA audio is silent by decision.
