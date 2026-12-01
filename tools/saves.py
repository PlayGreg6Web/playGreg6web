#!/usr/bin/env python3
"""List, export and import the native save containers (XGameSave local store).

On-disk layout (runtime/os/xgamesave_local.cpp):
  <root>/<config-id>/local/c-<container>/b-<blob>       blob bytes
  <root>/<config-id>/local/c-<container>/.display-name  optional UTF-8 text
Names use the store encoding: [a-z0-9_-] stay, 'A'-'Z' -> '^a'-'^z', others -> %XX.
<root> defaults to %LOCALAPPDATA%\\playgta6\\saves (the native runtime's default; ~/Library/Application
Support/playgta6/saves, $XDG_DATA_HOME or ~/.local/share/playgta6/saves elsewhere). list/export fall back
to the legacy %LOCALAPPDATA%\\playgta6web\\saves when the canonical root has no saves (and say so).
With `PLAYGTA6_DATA_ROOT` (or `--data-root DIR` before the command) set, the default is `<data root>/saves`.
The zip format is in docs/SAVE_ZIP_FORMAT.md.

  saves.py list   [--root DIR]
  saves.py export OUT.zip [--root DIR] [--config-id ID] [--force]
  saves.py import IN.zip  [--root DIR] [--config-id ID] [--force] [--dry-run]
  saves.py migrate --from OLD --to NEW [--force] [--dry-run]   (copies, verifies, never deletes OLD)

Only c-*/b-*/.display-name files are ever read or written. Import validates the whole zip first,
refuses to overwrite anything without --force, and swaps each container in atomically.
"""
import argparse
import datetime
import hashlib
import json
import os
import shutil
import sys
import zipfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import data_root  # noqa: E402

FORMAT = "pg6-saves"
FORMAT_VERSION = 1
MANIFEST = "manifest.json"
DISPLAY_FILE = ".display-name"
MAX_CONTAINER_NAME = 255
MAX_BLOB_NAME = 128
MAX_BLOB_BYTES = 16 * 1024 * 1024
MAX_DISPLAY = 255
MAX_ENCODED = 240
QUOTA_BYTES = 256 * 1024 * 1024
MAX_MANIFEST_BYTES = 8 * 1024 * 1024
MAX_ENTRIES = 20000
_IO_CHUNK = 256 * 1024
_counter = [0]
_UPPER_HEX = frozenset("0123456789ABCDEF")


class SaveError(Exception):
    pass


def _plain(c):
    return (97 <= c <= 122) or (48 <= c <= 57) or c in (95, 45)


_ENCODE_TABLE = tuple(
    chr(c) if _plain(c) else ("^" + chr(c + 32) if 65 <= c <= 90 else "%%%02X" % c)
    for c in range(256)
)
_ENCODE_LEN_TABLE = tuple(len(s) for s in _ENCODE_TABLE)


def encode(name):
    table = _ENCODE_TABLE
    return "".join(table[b] for b in name.encode("utf-8"))


def decode(text):
    """Inverse of encode; None when text is not the canonical encoding of valid UTF-8."""
    out = bytearray()
    i = 0
    n = len(text)
    hex_chars = _UPPER_HEX
    while i < n:
        c = text[i]
        if c == "^" and i + 1 < n and "a" <= text[i + 1] <= "z":
            out.append(ord(text[i + 1]) - 32)
            i += 2
        elif c == "%" and i + 2 < n and text[i + 1] in hex_chars and text[i + 2] in hex_chars:
            out.append(int(text[i + 1:i + 3], 16))
            i += 3
        else:
            oc = ord(c)
            if oc < 128 and _plain(oc):
                out.append(oc)
                i += 1
            else:
                return None
    try:
        name = out.decode("utf-8")
    except UnicodeDecodeError:
        return None
    return name if encode(name) == text else None


def valid_name(name, max_bytes):
    if not name:
        return False
    raw = name.encode("utf-8")
    if len(raw) > max_bytes:
        return False
    enc_len = 0
    len_table = _ENCODE_LEN_TABLE
    for b in raw:
        if b < 0x20 or b == 0x7F:
            return False
        enc_len += len_table[b]
        if enc_len > MAX_ENCODED:
            return False
    return True


def _app_data_base():
    if sys.platform == "win32":
        return os.environ.get("LOCALAPPDATA")
    if sys.platform == "darwin":
        h = os.environ.get("HOME")
        return h and os.path.join(h, "Library", "Application Support")
    base = os.environ.get("XDG_DATA_HOME")
    if not base and os.environ.get("HOME"):
        base = os.path.join(os.environ["HOME"], ".local", "share")
    return base


def default_root():
    """Canonical save root; must match default_save_dir() in runtime/os/xgamesave_local.cpp."""
    rooted = data_root.data_subdir("saves")
    if rooted is not None:
        return str(rooted)
    base = _app_data_base()
    return os.path.join(base, "playgta6", "saves") if base else "pg6-saves"


def legacy_root():
    """Old default (#1811 / early runtime builds); only ever read, or the source of `migrate`."""
    base = _app_data_base()
    return os.path.join(base, "playgta6web", "saves") if base else None


def _has_saves(root):
    """Fast short-circuiting check: True as soon as any valid save container exists under root."""
    try:
        with os.scandir(root) as root_it:
            for cfg_e in root_it:
                if not cfg_e.is_dir(follow_symlinks=False):
                    continue
                if decode(cfg_e.name) is None:
                    continue
                local = os.path.join(cfg_e.path, "local")
                try:
                    with os.scandir(local) as local_it:
                        for c_e in local_it:
                            if not c_e.name.startswith("c-") or not c_e.is_dir(follow_symlinks=False):
                                continue
                            cname = decode(c_e.name[2:])
                            if cname is not None and valid_name(cname, MAX_CONTAINER_NAME):
                                return True
                except OSError:
                    continue
    except OSError:
        return False
    return False


def resolve_root(explicit, fallback=True):
    """--root wins; else the canonical root, or the legacy one when only that holds saves."""
    if explicit:
        return explicit
    root = default_root()
    legacy = legacy_root()
    if fallback and legacy and not _has_saves(root) and _has_saves(legacy):
        print("note: no saves under %s; using legacy location %s (see `saves.py migrate`)" % (root, legacy),
              file=sys.stderr)
        return legacy
    return root


def _iso(ts):
    return datetime.datetime.fromtimestamp(ts, datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _sha_file(path):
    with open(path, "rb") as fh:
        if hasattr(hashlib, "file_digest"):
            return hashlib.file_digest(fh, "sha256").hexdigest()
        h = hashlib.sha256()
        buf = bytearray(_IO_CHUNK)
        mv = memoryview(buf)
        while True:
            n = fh.readinto(buf)
            if not n:
                break
            h.update(mv[:n])
        return h.hexdigest()


def _regular(path):
    return os.path.isfile(path) and not os.path.islink(path)


def scan(root, config_id=None):
    """Returns [{config_id, dir, containers:[...]}], sorted; skips anything that is not a save file."""
    titles = []
    try:
        with os.scandir(root) as it:
            cfg_entries = sorted(it, key=lambda e: e.name)
    except OSError:
        return titles
    for cfg_e in cfg_entries:
        try:
            if not cfg_e.is_dir(follow_symlinks=False):
                continue
        except OSError:
            continue
        cfg = decode(cfg_e.name)
        if cfg is None:
            continue
        if config_id is not None and cfg != config_id:
            continue
        local = os.path.join(cfg_e.path, "local")
        try:
            with os.scandir(local) as it:
                c_entries = sorted(it, key=lambda e: e.name)
        except OSError:
            continue
        containers = []
        for c_e in c_entries:
            cdir = c_e.name
            if not cdir.startswith("c-"):
                continue
            try:
                if not c_e.is_dir(follow_symlinks=False):
                    continue
            except OSError:
                continue
            cname = decode(cdir[2:])
            if cname is None or not valid_name(cname, MAX_CONTAINER_NAME):
                continue
            cpath = c_e.path
            blobs, newest = [], 0.0
            display = ""
            try:
                with os.scandir(cpath) as it:
                    b_entries = sorted(it, key=lambda e: e.name)
            except OSError:
                continue
            for b_e in b_entries:
                fname = b_e.name
                if fname == DISPLAY_FILE:
                    try:
                        if b_e.is_file(follow_symlinks=False):
                            dst = b_e.stat(follow_symlinks=False)
                            if dst.st_size <= MAX_DISPLAY:
                                with open(b_e.path, "rb") as fh:
                                    display = fh.read().decode("utf-8", "replace")
                    except OSError:
                        pass
                    continue
                if not fname.startswith("b-"):
                    continue
                try:
                    if not b_e.is_file(follow_symlinks=False):
                        continue
                    bname = decode(fname[2:])
                    if bname is None or not valid_name(bname, MAX_BLOB_NAME):
                        continue
                    st = b_e.stat(follow_symlinks=False)
                except OSError:
                    continue
                if st.st_mtime > newest:
                    newest = st.st_mtime
                blobs.append({"name": bname, "file": fname, "size": st.st_size,
                              "modified": _iso(st.st_mtime), "path": b_e.path})
            containers.append({"name": cname, "dir": cdir, "display_name": display,
                               "modified": _iso(newest) if blobs else None, "blobs": blobs, "path": cpath})
        if containers:
            titles.append({"config_id": cfg, "dir": cfg_e.name, "containers": containers})
    return titles


def cmd_list(args):
    args.root = resolve_root(args.root)
    titles = scan(args.root)
    if not titles:
        print("no saves under %s" % args.root)
        return 0
    for t in titles:
        print("title %s" % t["config_id"])
        for c in t["containers"]:
            total = sum(b["size"] for b in c["blobs"])
            disp = " (%s)" % c["display_name"] if c["display_name"] else ""
            print("  %s%s: %d blobs, %d bytes, modified %s"
                  % (c["name"], disp, len(c["blobs"]), total, c["modified"] or "-"))
    return 0


def cmd_export(args):
    args.root = resolve_root(args.root)
    titles = scan(args.root, args.config_id)
    if not titles:
        raise SaveError("nothing to export under %s" % args.root)
    if os.path.exists(args.out) and not args.force:
        raise SaveError("%s exists (use --force to overwrite)" % args.out)
    tmp = "%s.tmp-%d" % (args.out, os.getpid())
    man_titles = []
    file_count = 0
    buf = bytearray(_IO_CHUNK)
    mv = memoryview(buf)
    try:
        with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
            for t in titles:
                mc = []
                for c in t["containers"]:
                    mb = []
                    for b in c["blobs"]:
                        if b["size"] > MAX_BLOB_BYTES:
                            raise SaveError("blob %s/%s exceeds %d bytes" % (c["name"], b["name"], MAX_BLOB_BYTES))
                        arc = "saves/%s/%s/%s" % (t["dir"], c["dir"], b["file"])
                        with open(b["path"], "rb") as fh:
                            mt = os.fstat(fh.fileno()).st_mtime
                            ts = max(mt, 315532800)
                            zi = zipfile.ZipInfo(arc, datetime.datetime.fromtimestamp(ts).timetuple()[:6])
                            zi.compress_type = zipfile.ZIP_DEFLATED
                            zi.external_attr = 0o100644 << 16
                            h = hashlib.sha256()
                            size = 0
                            with z.open(zi, "w") as zout:
                                while True:
                                    n = fh.readinto(buf)
                                    if not n:
                                        break
                                    size += n
                                    if size > MAX_BLOB_BYTES:
                                        raise SaveError("blob %s/%s exceeds %d bytes" % (c["name"], b["name"], MAX_BLOB_BYTES))
                                    chunk = mv[:n]
                                    h.update(chunk)
                                    zout.write(chunk)
                        file_count += 1
                        mb.append({"name": b["name"], "file": arc, "size": size,
                                   "sha256": h.hexdigest(), "modified": b["modified"]})
                    entry = {"name": c["name"], "modified": c["modified"], "blobs": mb}
                    if c["display_name"]:
                        data = c["display_name"].encode("utf-8")
                        arc = "saves/%s/%s/%s" % (t["dir"], c["dir"], DISPLAY_FILE)
                        mt = os.stat(os.path.join(c["path"], DISPLAY_FILE)).st_mtime
                        ts = max(mt, 315532800)
                        zi = zipfile.ZipInfo(arc, datetime.datetime.fromtimestamp(ts).timetuple()[:6])
                        zi.compress_type = zipfile.ZIP_DEFLATED
                        zi.external_attr = 0o100644 << 16
                        z.writestr(zi, data)
                        file_count += 1
                        entry["display_name"] = c["display_name"]
                        entry["display_name_file"] = arc
                    mc.append(entry)
                man_titles.append({"config_id": t["config_id"], "containers": mc})
            manifest = {"format": FORMAT, "format_version": FORMAT_VERSION,
                        "created": _iso(datetime.datetime.now().timestamp()),
                        "source": "native", "titles": man_titles}
            z.writestr(MANIFEST, json.dumps(manifest, indent=2, sort_keys=True))
        os.replace(tmp, args.out)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    print("exported %d containers (%d files) to %s"
          % (sum(len(t["containers"]) for t in man_titles), file_count, args.out))
    return 0


def _safe_arc(name):
    if name.startswith("/") or "\\" in name or ".." in name.split("/") or ":" in name or "\x00" in name:
        raise SaveError("unsafe path in zip: %r" % name)


def _read_zip_bounded(z, zi, max_bytes):
    """Read a zip entry with an enforced decompressed byte cap; returns (bytes, sha256_hex)."""
    h = hashlib.sha256()
    chunks = []
    total = 0
    with z.open(zi, "r") as zin:
        while True:
            chunk = zin.read(_IO_CHUNK)
            if not chunk:
                break
            total += len(chunk)
            if total > max_bytes:
                return None, None
            h.update(chunk)
            chunks.append(chunk)
    data = chunks[0] if len(chunks) == 1 else b"".join(chunks)
    return data, h.hexdigest()


def read_zip(path):
    """Validates a save zip; returns [(config_id, container, display_name, {blob_name: bytes})]."""
    try:
        z = zipfile.ZipFile(path)
    except (zipfile.BadZipFile, OSError) as e:
        raise SaveError("not a readable zip: %s" % e)
    with z:
        infos = z.infolist()
        if len(infos) > MAX_ENTRIES:
            raise SaveError("too many zip entries")
        by_name = {}
        for zi in infos:
            _safe_arc(zi.filename)
            if zi.filename.endswith("/"):
                continue
            if zi.filename in by_name:
                raise SaveError("duplicate zip entry %s" % zi.filename)
            if (zi.external_attr >> 16) & 0o170000 == 0o120000:
                raise SaveError("symlink entry %s" % zi.filename)
            by_name[zi.filename] = zi
        mi = by_name.get(MANIFEST)
        if mi is None or mi.file_size > MAX_MANIFEST_BYTES:
            raise SaveError("missing or oversized %s" % MANIFEST)
        try:
            raw_man, _ = _read_zip_bounded(z, mi, MAX_MANIFEST_BYTES)
            if raw_man is None:
                raise SaveError("missing or oversized %s" % MANIFEST)
            man = json.loads(raw_man.decode("utf-8"))
        except (ValueError, zipfile.BadZipFile) as e:
            raise SaveError("bad manifest: %s" % e)
        if not isinstance(man, dict) or man.get("format") != FORMAT:
            raise SaveError("not a %s archive" % FORMAT)
        if man.get("format_version") != FORMAT_VERSION:
            raise SaveError("unsupported format_version %r (this tool reads %d)"
                            % (man.get("format_version"), FORMAT_VERSION))
        used, out, seen_cont = set(), [], set()
        for t in man.get("titles") or []:
            cfg = t.get("config_id") if isinstance(t, dict) else None
            if not isinstance(cfg, str) or not cfg or len(encode(cfg)) > MAX_ENCODED:
                raise SaveError("bad title config_id %r" % (cfg,))
            enc_cfg = encode(cfg)
            title_bytes = 0
            for c in t.get("containers") or []:
                name = c.get("name") if isinstance(c, dict) else None
                if not isinstance(name, str) or not valid_name(name, MAX_CONTAINER_NAME):
                    raise SaveError("bad container name %r" % (name,))
                if (cfg, name) in seen_cont:
                    raise SaveError("duplicate container %s/%s" % (cfg, name))
                seen_cont.add((cfg, name))
                base = "saves/%s/c-%s/" % (enc_cfg, encode(name))
                blobs = {}
                for b in c.get("blobs") or []:
                    bn = b.get("name") if isinstance(b, dict) else None
                    if not isinstance(bn, str) or not valid_name(bn, MAX_BLOB_NAME) or bn in blobs:
                        raise SaveError("bad or duplicate blob name %r in %s" % (bn, name))
                    arc = base + "b-" + encode(bn)
                    if b.get("file") != arc or arc not in by_name:
                        raise SaveError("blob %s/%s: file entry missing or misnamed" % (name, bn))
                    zi = by_name[arc]
                    if zi.file_size > MAX_BLOB_BYTES or b.get("size") != zi.file_size:
                        raise SaveError("blob %s/%s: size mismatch or too large" % (name, bn))
                    data, digest = _read_zip_bounded(z, zi, MAX_BLOB_BYTES)
                    if data is None:
                        raise SaveError("blob %s/%s: size mismatch or too large" % (name, bn))
                    if len(data) != b["size"] or digest != b.get("sha256"):
                        raise SaveError("blob %s/%s: checksum mismatch" % (name, bn))
                    used.add(arc)
                    blobs[bn] = data
                    title_bytes += len(data)
                disp = c.get("display_name", "")
                if not isinstance(disp, str) or len(disp.encode("utf-8")) > MAX_DISPLAY:
                    raise SaveError("bad display_name in %s" % name)
                if disp:
                    darc = base + DISPLAY_FILE
                    if c.get("display_name_file") != darc or darc not in by_name:
                        raise SaveError("display name file missing for %s" % name)
                    dzi = by_name[darc]
                    if dzi.file_size > MAX_DISPLAY:
                        raise SaveError("display name mismatch for %s" % name)
                    ddata, _ = _read_zip_bounded(z, dzi, MAX_DISPLAY)
                    if ddata != disp.encode("utf-8"):
                        raise SaveError("display name mismatch for %s" % name)
                    used.add(darc)
                out.append((cfg, name, disp, blobs))
            if title_bytes > QUOTA_BYTES:
                raise SaveError("title %s exceeds the %d byte quota" % (cfg, QUOTA_BYTES))
        extra = set(by_name) - used - {MANIFEST}
        if extra:
            raise SaveError("unlisted entries in zip: %s" % ", ".join(sorted(extra)[:5]))
        return out


def _write_file(path, data):
    with open(path, "wb") as fh:
        fh.write(data)
        fh.flush()
        os.fsync(fh.fileno())


def _stream_copy_and_hash(src_path, dst_path, buf, mv):
    """Stream-copy src_path to dst_path with fsync; returns hex SHA-256 of copied bytes."""
    h = hashlib.sha256()
    with open(src_path, "rb") as fin, open(dst_path, "wb") as fout:
        while True:
            n = fin.readinto(buf)
            if not n:
                break
            chunk = mv[:n]
            h.update(chunk)
            fout.write(chunk)
        fout.flush()
        os.fsync(fout.fileno())
    return h.hexdigest()


def _container_bytes(cpath):
    total = 0
    try:
        with os.scandir(cpath) as it:
            for e in it:
                if e.name.startswith("b-"):
                    try:
                        if e.is_file(follow_symlinks=False):
                            total += e.stat(follow_symlinks=False).st_size
                    except OSError:
                        pass
    except OSError:
        pass
    return total


def _title_used(local):
    total = 0
    try:
        with os.scandir(local) as it:
            for e in it:
                if e.name.startswith("c-"):
                    try:
                        if e.is_dir(follow_symlinks=False):
                            total += _container_bytes(e.path)
                    except OSError:
                        pass
    except OSError:
        pass
    return total


def _swap_in(fresh, aside, dest):
    had = os.path.isdir(dest)
    if had:
        os.rename(dest, aside)
    try:
        os.rename(fresh, dest)
    except OSError:
        if had:
            os.rename(aside, dest)
        raise
    if had:
        shutil.rmtree(aside, ignore_errors=True)


def _install(root, cfg, name, disp, blobs):
    """Atomically (re)place one container under root."""
    local = os.path.join(root, encode(cfg), "local")
    os.makedirs(local, exist_ok=True)
    base = "c-" + encode(name)
    _counter[0] += 1
    tag = "-%d%d" % (os.getpid(), _counter[0])
    fresh = os.path.join(local, ".new-" + base + tag)  # same names the runtime's crash recovery knows
    aside = os.path.join(local, ".old-" + base + tag)
    dest = os.path.join(local, base)
    shutil.rmtree(fresh, ignore_errors=True)
    os.mkdir(fresh)
    try:
        for bn, data in blobs.items():
            _write_file(os.path.join(fresh, "b-" + encode(bn)), data)
        if disp:
            _write_file(os.path.join(fresh, DISPLAY_FILE), disp.encode("utf-8"))
        _swap_in(fresh, aside, dest)
    finally:
        shutil.rmtree(fresh, ignore_errors=True)


def _install_streaming(root, cfg, name, disp, blob_entries, buf, mv):
    """Atomically stream-copy a container from disk paths into root; returns {blob_name: sha256}."""
    local = os.path.join(root, encode(cfg), "local")
    os.makedirs(local, exist_ok=True)
    base = "c-" + encode(name)
    _counter[0] += 1
    tag = "-%d%d" % (os.getpid(), _counter[0])
    fresh = os.path.join(local, ".new-" + base + tag)
    aside = os.path.join(local, ".old-" + base + tag)
    dest = os.path.join(local, base)
    shutil.rmtree(fresh, ignore_errors=True)
    os.mkdir(fresh)
    digests = {}
    try:
        for b in blob_entries:
            dst_file = os.path.join(fresh, b["file"])
            digests[b["name"]] = (_stream_copy_and_hash(b["path"], dst_file, buf, mv), b["file"])
        if disp:
            _write_file(os.path.join(fresh, DISPLAY_FILE), disp.encode("utf-8"))
        _swap_in(fresh, aside, dest)
    finally:
        shutil.rmtree(fresh, ignore_errors=True)
    return digests


def cmd_import(args):
    items = read_zip(args.zip)
    if args.config_id is not None:
        items = [i for i in items if i[0] == args.config_id]
    if not items:
        raise SaveError("no matching containers in %s" % args.zip)
    root = args.root = resolve_root(args.root, fallback=False)

    def dest_of(cfg, name):
        return os.path.join(root, encode(cfg), "local", "c-" + encode(name))

    conflicts = [(c, n) for c, n, _, _ in items if os.path.exists(dest_of(c, n))]
    if conflicts and not args.force:
        raise SaveError("would overwrite existing containers (use --force): "
                        + ", ".join("%s/%s" % x for x in conflicts))
    conflict_set = set(conflicts)
    by_cfg = {}
    for item in items:
        by_cfg.setdefault(item[0], []).append(item)
    for cfg in sorted(by_cfg):
        cfg_items = by_cfg[cfg]
        local = os.path.join(root, encode(cfg), "local")
        keep = _title_used(local) - sum(_container_bytes(dest_of(c, n)) for c, n, _, _ in cfg_items)
        incoming = sum(len(d) for _, _, _, bl in cfg_items for d in bl.values())
        if keep + incoming > QUOTA_BYTES:
            raise SaveError("title %s would exceed the %d byte quota" % (cfg, QUOTA_BYTES))
    if args.dry_run:
        for c, n, _, bl in items:
            print("would import %s/%s (%d blobs)%s" % (c, n, len(bl), " [replace]" if (c, n) in conflict_set else ""))
        return 0
    for cfg, name, disp, blobs in items:
        _install(root, cfg, name, disp, blobs)
        print("imported %s/%s (%d blobs)" % (cfg, name, len(blobs)))
    return 0


def cmd_migrate(args):
    src, dst = args.src, args.dst
    if os.path.abspath(src) == os.path.abspath(dst):
        raise SaveError("--from and --to are the same directory")
    titles = scan(src)
    if not titles:
        raise SaveError("no saves under %s" % src)
    done = skipped = 0
    buf = bytearray(_IO_CHUNK)
    mv = memoryview(buf)
    for t in titles:
        for c in t["containers"]:
            dest = os.path.join(dst, t["dir"], "local", c["dir"])
            if os.path.exists(dest) and not args.force:
                print("skip %s/%s (exists in %s; use --force to replace)" % (t["config_id"], c["name"], dst))
                skipped += 1
                continue
            blobs = c["blobs"]
            if args.dry_run:
                print("would copy %s/%s (%d blobs)" % (t["config_id"], c["name"], len(blobs)))
                continue
            digests = _install_streaming(dst, t["config_id"], c["name"], c["display_name"], blobs, buf, mv)
            for bn, (expected_sha, bfile) in digests.items():  # verify what landed on disk via streaming digest
                if _sha_file(os.path.join(dest, bfile)) != expected_sha:
                    raise SaveError("verification failed for %s/%s/%s" % (t["config_id"], c["name"], bn))
            print("copied %s/%s (%d blobs, verified)" % (t["config_id"], c["name"], len(blobs)))
            done += 1
    print("%d copied, %d skipped; %s was left untouched" % (done, skipped, src))
    return 0


def main(argv=None):
    p = argparse.ArgumentParser(description="List, export and import native save containers.")
    data_root.add_data_root_arg(p)
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("list", "export", "import"):
        s = sub.add_parser(name)
        s.add_argument("--root", default=None, help="save root (default: %s)" % default_root())
        if name == "export":
            s.add_argument("out")
            s.add_argument("--config-id")
            s.add_argument("--force", action="store_true")
        if name == "import":
            s.add_argument("zip")
            s.add_argument("--config-id")
            s.add_argument("--force", action="store_true")
            s.add_argument("--dry-run", action="store_true")
    s = sub.add_parser("migrate", help="copy saves from one root to another (never deletes the source)")
    s.add_argument("--from", dest="src", required=True)
    s.add_argument("--to", dest="dst", required=True)
    s.add_argument("--force", action="store_true")
    s.add_argument("--dry-run", action="store_true")
    args = p.parse_args(argv)
    data_root.apply_data_root_arg(args.data_root)
    try:
        return {"list": cmd_list, "export": cmd_export, "import": cmd_import, "migrate": cmd_migrate}[args.cmd](args)
    except SaveError as e:
        print("error: %s" % e, file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
