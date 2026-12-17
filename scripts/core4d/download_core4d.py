#!/usr/bin/env python3
"""
Download the CORE4D-Real sample used by the ground-truth validation (stdlib only).

CORE4D (Liu et al., "CORE4D: A 4D Human-Object-Human Interaction Dataset for Collaborative Object
REarrangement", CVPR 2025, CC BY 4.0) is hosted as huge split zips on Hugging Face
(dataset ``leolyliu/CORE4D``). This script reads each zip's central directory with HTTP Range
requests and fetches only the entries it needs, so the 16 sequences cost a few GB, not 100 GB.

Run from the repo root (stdlib only, any venv):
    python scripts/core4d/download_core4d.py [--out data/core4d] [--sequences 20231108/108 ...]
        [--dry-run]

Fetched, per run:
  object_models.zip and camera_parameters.zip   every entry (small)
  human_object_motions.zip                      human_object_motions/<date>/<seq>/*
  human_object_segmentations.zip                human_object_segmentations/<date>/<seq>/*
  allocentric_RGB_videos_*                      allocentric_RGBD_videos_mp4/<date>/<seq>/*
                                                (stored as <out>/<date>/<seq>/camera<c>/color.mp4)

Files that already exist with the right size are skipped, so a run can be repeated or resumed.
``--dry-run`` reads only the central directories and prints what would be fetched.
Default sequences: ``scripts/core4d/sequences.json`` (16 ids, see ``scripts/core4d/index.md``).
Socket timeout 60 s, 5 retries per range read.
"""

import argparse
import json
import struct
import sys
import urllib.request
import zlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = "leolyliu/CORE4D"
BASE = "https://huggingface.co/datasets/%s/resolve/main/" % REPO
API = "https://huggingface.co/api/datasets/%s/tree/main/" % REPO
TIMEOUT_S = 60
RETRIES = 5
TAIL_BYTES = 70000  # enough to hold the end-of-central-directory records

# key -> (remote path of the zip, or of the folder holding its split parts, entry prefix per seq)
# The rgb videos are split into 10 GB parts that concatenate into one zip.
ARCHIVES = {
    "obj": "CORE4D_Real/object_models.zip",
    "cam": "CORE4D_Real/camera_parameters.zip",
    "mot": "CORE4D_Real/human_object_motions.zip",
    "seg": "CORE4D_Real/human_object_segmentations.zip",
    "rgb": "CORE4D_Real/allocentric_RGB_videos/",
}
RGB_STRIP = "allocentric_RGBD_videos_mp4/"


def default_sequences():
    return json.loads((HERE / "sequences.json").read_text())


def range_read(url, start, end, tries=RETRIES):
    """Bytes start..end (inclusive) of a remote file, retried on any network error."""
    last = None
    for i in range(tries):
        try:
            req = urllib.request.Request(
                url, headers={"Range": "bytes=%d-%d" % (start, end), "User-Agent": "core4d-fetch"}
            )
            with urllib.request.urlopen(req, timeout=TIMEOUT_S) as r:
                return r.read()
        except Exception as e:  # noqa: BLE001 - retry on anything (timeouts, 5xx, resets)
            last = e
            print("retry %d/%d %s" % (i + 1, tries, e), file=sys.stderr, flush=True)
    raise RuntimeError("range read failed: %s" % last)


def list_parts(remote):
    """(path, size) of the zip file or of the sorted split parts under a folder (HF tree API)."""
    if remote.endswith("/"):
        with urllib.request.urlopen(API + remote.rstrip("/"), timeout=TIMEOUT_S) as r:
            items = json.loads(r.read())
        files = sorted((f["path"], f["size"]) for f in items if f["type"] == "file")
        return files
    with urllib.request.urlopen(API + remote.rsplit("/", 1)[0], timeout=TIMEOUT_S) as r:
        items = json.loads(r.read())
    return [(f["path"], f["size"]) for f in items if f["path"] == remote]


def parse_eocd(tail):
    """(entries, cd_size, cd_offset) from the tail of a zip; zip64 record wins if present."""
    i = tail.rfind(b"PK\x05\x06")
    if i < 0:
        raise ValueError("no end-of-central-directory record")
    entries = struct.unpack("<H", tail[i + 10 : i + 12])[0]
    cd_size, cd_off = struct.unpack("<II", tail[i + 12 : i + 20])
    j = tail.rfind(b"PK\x06\x06", 0, i)
    if j >= 0:
        entries, cd_size, cd_off = struct.unpack("<QQQ", tail[j + 32 : j + 56])
    return entries, cd_size, cd_off


def parse_central_directory(cd):
    """Entries as (name, compressed size, size, method, local header offset)."""
    out, p = [], 0
    while p + 46 <= len(cd) and cd[p : p + 4] == b"PK\x01\x02":
        method = struct.unpack("<H", cd[p + 10 : p + 12])[0]
        csize, usize = struct.unpack("<II", cd[p + 20 : p + 28])
        nlen, xlen, clen = struct.unpack("<HHH", cd[p + 28 : p + 34])
        off = struct.unpack("<I", cd[p + 42 : p + 46])[0]
        name = cd[p + 46 : p + 46 + nlen].decode("utf8", "replace")
        extra = cd[p + 46 + nlen : p + 46 + nlen + xlen]
        q = 0
        while q + 4 <= len(extra):
            hid, hl = struct.unpack("<HH", extra[q : q + 4])
            if hid == 1:  # zip64: only the fields that overflowed are present, in this order
                vals, k = extra[q + 4 : q + 4 + hl], 0
                if usize == 0xFFFFFFFF:
                    usize = struct.unpack("<Q", vals[k : k + 8])[0]
                    k += 8
                if csize == 0xFFFFFFFF:
                    csize = struct.unpack("<Q", vals[k : k + 8])[0]
                    k += 8
                if off == 0xFFFFFFFF:
                    off = struct.unpack("<Q", vals[k : k + 8])[0]
                    k += 8
            q += 4 + hl
        out.append((name, csize, usize, method, off))
        p += 46 + nlen + xlen + clen
    return out


class RemoteZip:
    """A zip made of one or more remote parts (concatenated), read by byte ranges."""

    def __init__(self, parts):
        self.parts = [p for p, _ in parts]
        self.sizes = [s for _, s in parts]
        self.entries = {}

    def read_global(self, start, end):
        """Bytes start..end (inclusive) of the concatenation of all parts."""
        buf, base = b"", 0
        for part, size in zip(self.parts, self.sizes):
            lo, hi = max(start, base), min(end, base + size - 1)
            if lo <= hi:
                buf += range_read(BASE + part, lo - base, hi - base)
            base += size
        return buf

    def load_directory(self):
        total = sum(self.sizes)
        n = min(TAIL_BYTES, total)
        _, cd_size, cd_off = parse_eocd(self.read_global(total - n, total - 1))
        cd = self.read_global(cd_off, cd_off + cd_size - 1)
        self.entries = {e[0]: e for e in parse_central_directory(cd)}
        return self

    def read(self, name):
        _, csize, usize, method, off = self.entries[name]
        hdr = self.read_global(off, off + 29)
        if hdr[:4] != b"PK\x03\x04":
            raise ValueError("bad local header for %s" % name)
        nlen, xlen = struct.unpack("<HH", hdr[26:30])
        start = off + 30 + nlen + xlen
        data = self.read_global(start, start + csize - 1) if csize else b""
        if method == 8:
            data = zlib.decompressobj(-15).decompress(data)
        elif method != 0:
            raise ValueError("unsupported compression method %d for %s" % (method, name))
        if len(data) != usize:
            raise ValueError("size mismatch for %s: %d != %d" % (name, len(data), usize))
        return data

    def save(self, name, dest):
        """Write one entry to ``dest`` unless it already exists with the right size."""
        dest = Path(dest)
        if dest.exists() and dest.stat().st_size == self.entries[name][2]:
            return False
        dest.parent.mkdir(parents=True, exist_ok=True)
        part = dest.with_name(dest.name + ".part")
        part.write_bytes(self.read(name))
        part.replace(dest)
        return True


def plan(zips, sequences):
    """(zip key, entry name, destination relative to --out) for everything to fetch."""
    todo = [("obj", n, n) for n in zips["obj"].entries] + [
        ("cam", n, n) for n in zips["cam"].entries
    ]
    for seq in sequences:
        for key, prefix in (
            ("mot", "human_object_motions/%s/" % seq),
            ("seg", "human_object_segmentations/%s/" % seq),
            ("rgb", RGB_STRIP + seq + "/"),
        ):
            for n in zips[key].entries:
                if n.startswith(prefix):
                    todo.append((key, n, n[len(RGB_STRIP) :] if key == "rgb" else n))
    return [t for t in todo if not t[1].endswith("/")]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", default="data/core4d")
    ap.add_argument("--sequences", nargs="*", help="<date>/<seq> ids (default: sequences.json)")
    ap.add_argument("--dry-run", action="store_true", help="list entries, download nothing")
    args = ap.parse_args()
    seqs = args.sequences or default_sequences()
    out = Path(args.out)

    zips = {}
    for key, remote in ARCHIVES.items():
        parts = list_parts(remote)
        if not parts:
            raise SystemExit("remote file not found: %s" % remote)
        zips[key] = RemoteZip(parts).load_directory()
        print(
            "%s: %d entries in %d part(s)" % (key, len(zips[key].entries), len(parts)), flush=True
        )
    todo = plan(zips, seqs)
    missing = [
        s
        for s in seqs
        if not any(k == "mot" and n.startswith("human_object_motions/%s/" % s) for k, n, _ in todo)
    ]
    if missing:
        raise SystemExit("no motion entries for: %s" % ", ".join(missing))
    if args.dry_run:
        total = sum(zips[k].entries[n][2] for k, n, _ in todo)
        print("%d entries, %.2f GB uncompressed" % (len(todo), total / 1e9))
        return
    fetched = 0
    for i, (key, name, rel) in enumerate(todo):
        fetched += zips[key].save(name, out / rel)
        if i % 50 == 0 or i == len(todo) - 1:
            print("[%d/%d] %s" % (i + 1, len(todo), rel), flush=True)
    out.mkdir(parents=True, exist_ok=True)
    (out / "sequences.json").write_text(json.dumps(seqs))
    print("done: %d fetched, %d already present" % (fetched, len(todo) - fetched))


if __name__ == "__main__":
    main()
