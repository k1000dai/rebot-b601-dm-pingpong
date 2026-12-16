"""Salvage the readable messages of a truncated/corrupted RealSense .db3 recording.

A .db3 recording is an SQLite database (rosbag2 layout: tables ``topics`` and
``messages``). When the file is cut short (e.g. an interrupted copy), SQLite
refuses to open it at all ("database disk image is malformed"), even though
most of the data is still in the file.

This script does not use SQLite to read the broken file. It walks the raw
4096-byte pages itself (SQLite file format, https://sqlite.org/fileformat.html):
every "table leaf" page holds rows; a large row (an image) continues on a
chain of "overflow" pages. Rows whose pages all exist in the file are kept;
rows that point past the end of the file are dropped. The kept rows are
written to a new, valid .db3 that librealsense can play back.

The input file is only read, never modified.

Usage:
  uv run python scripts/salvage_db3.py logs/real/<run>/camera.db3 \
      --out logs/real/<run>/camera_salvaged.db3
"""

from __future__ import annotations

import argparse
import mmap
import sqlite3
import struct
from pathlib import Path

LEAF_TABLE = 0x0D


def read_varint(buf, pos: int) -> tuple[int, int]:
  """SQLite varint (1-9 bytes, big-endian). Returns (value, new_pos)."""
  v = 0
  for i in range(8):
    b = buf[pos + i]
    v = (v << 7) | (b & 0x7F)
    if b < 0x80:
      return v, pos + i + 1
  return (v << 8) | buf[pos + 8], pos + 9


def decode_record(payload: bytes) -> list:
  """Decode an SQLite record (header of serial types + values)."""
  hdr_size, p = read_varint(payload, 0)
  types = []
  while p < hdr_size:
    t, p = read_varint(payload, p)
    types.append(t)
  vals = []
  q = hdr_size
  int_sizes = {1: 1, 2: 2, 3: 3, 4: 4, 5: 6, 6: 8}
  for t in types:
    if t == 0:
      vals.append(None)
    elif t in int_sizes:
      n = int_sizes[t]
      vals.append(int.from_bytes(payload[q:q + n], "big", signed=True))
      q += n
    elif t == 7:
      vals.append(struct.unpack(">d", payload[q:q + 8])[0])
      q += 8
    elif t == 8:
      vals.append(0)
    elif t == 9:
      vals.append(1)
    elif t >= 12 and t % 2 == 0:
      n = (t - 12) // 2
      vals.append(bytes(payload[q:q + n]))
      q += n
    elif t >= 13:
      n = (t - 13) // 2
      vals.append(bytes(payload[q:q + n]).decode("utf-8", "replace"))
      q += n
    else:
      raise ValueError(f"bad serial type {t}")
  if q > len(payload):
    raise ValueError("record longer than payload")
  return vals


class RawDb:
  def __init__(self, path: Path):
    self.f = open(path, "rb")
    self.mm = mmap.mmap(self.f.fileno(), 0, access=mmap.ACCESS_READ)
    hdr = self.mm[:100]
    if hdr[:16] != b"SQLite format 3\x00":
      raise ValueError("not an SQLite file")
    ps = struct.unpack(">H", hdr[16:18])[0]
    self.page_size = 65536 if ps == 1 else ps
    self.usable = self.page_size - hdr[20]
    self.n_pages_file = len(self.mm) // self.page_size
    self.n_pages_header = struct.unpack(">I", hdr[28:32])[0]

  def page(self, pgno: int) -> memoryview | None:
    if pgno < 1 or pgno > self.n_pages_file:
      return None
    off = (pgno - 1) * self.page_size
    return memoryview(self.mm)[off:off + self.page_size]

  def leaf_cells(self, pgno: int):
    """Yield (rowid, payload_bytes) of a table-leaf page. payload None = lost."""
    pg = self.page(pgno)
    base = 100 if pgno == 1 else 0
    if pg is None or pg[base] != LEAF_TABLE:
      return
    n_cells = struct.unpack(">H", pg[base + 3:base + 5])[0]
    U = self.usable
    X = U - 35
    M = ((U - 12) * 32 // 255) - 23
    for i in range(n_cells):
      try:
        cp = struct.unpack(">H", pg[base + 8 + 2 * i:base + 10 + 2 * i])[0]
        if cp >= self.page_size:
          continue
        P, p = read_varint(pg, cp)
        rowid, p = read_varint(pg, p)
        if P <= X:
          yield rowid, bytes(pg[p:p + P])
          continue
        K = M + ((P - M) % (U - 4))
        local = K if K <= X else M
        parts = [bytes(pg[p:p + local])]
        remaining = P - local
        ovf = struct.unpack(">I", pg[p + local:p + local + 4])[0]
        ok = True
        seen = 0
        while remaining > 0:
          op = self.page(ovf)
          seen += 1
          if op is None or seen > self.n_pages_file:
            ok = False
            break
          n = min(remaining, U - 4)
          parts.append(bytes(op[4:4 + n]))
          remaining -= n
          ovf = struct.unpack(">I", op[0:4])[0]
        yield rowid, (b"".join(parts) if ok else None)
      except (IndexError, struct.error, ValueError):
        continue


def main():
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument("src", type=Path, help="Broken .db3 (read only)")
  ap.add_argument("--out", type=Path, required=True, help="New .db3 to write (must not exist)")
  args = ap.parse_args()
  if args.out.exists():
    raise SystemExit(f"{args.out} already exists")

  db = RawDb(args.src)
  print(f"page size {db.page_size}, pages in file {db.n_pages_file}, "
        f"pages per header {db.n_pages_header} "
        f"({100 * db.n_pages_file / max(db.n_pages_header, 1):.1f}% present)")

  schema_sql: list[tuple[str, str]] = []  # (type, sql)
  topics: dict[int, list] = {}
  messages: dict[int, list] = {}
  lost = 0
  for pgno in range(1, db.n_pages_file + 1):
    pg = db.page(pgno)
    if pg[100 if pgno == 1 else 0] != LEAF_TABLE:
      continue
    for rowid, payload in db.leaf_cells(pgno):
      if payload is None:
        lost += 1
        continue
      try:
        vals = decode_record(payload)
      except (ValueError, IndexError):
        continue
      # Tell the three tables apart by the shape of their rows.
      if (pgno == 1 or len(vals) == 5) and vals and vals[0] in ("table", "index") and isinstance(vals[4], str):
        schema_sql.append((vals[0], vals[4]))
      elif len(vals) == 5 and isinstance(vals[1], str) and isinstance(vals[2], str):
        topics[rowid] = [rowid, *vals[1:]]
      elif len(vals) == 4 and isinstance(vals[1], int) and isinstance(vals[2], int) and isinstance(vals[3], bytes):
        messages[rowid] = [rowid, vals[1], vals[2], vals[3]]

  print(f"schema entries {len(schema_sql)}, topics {len(topics)}, "
        f"messages kept {len(messages)}, messages lost (pages missing) {lost}")
  if not schema_sql or not topics or not messages:
    raise SystemExit("Not enough data recovered to write a .db3")

  out = sqlite3.connect(args.out)
  for kind, sql in schema_sql:
    if kind == "table":
      out.execute(sql)
  out.executemany("INSERT INTO topics VALUES (?,?,?,?,?)", [topics[k] for k in sorted(topics)])
  out.executemany("INSERT INTO messages VALUES (?,?,?,?)", [messages[k] for k in sorted(messages)])
  for kind, sql in schema_sql:
    if kind == "index":
      out.execute(sql)
  out.commit()
  out.close()

  ids = sorted(messages)
  ts = sorted(m[2] for m in messages.values())
  print(f"message ids {ids[0]}..{ids[-1]}, time span {(ts[-1] - ts[0]) / 1e9:.1f} s")
  per_topic: dict[int, int] = {}
  for m in messages.values():
    per_topic[m[1]] = per_topic.get(m[1], 0) + 1
  for tid in sorted(per_topic):
    name = topics.get(tid, [None, f"<topic {tid}>"])[1]
    if "image" in name:
      print(f"  {name}: {per_topic[tid]}")
  print(f"wrote {args.out}")


if __name__ == "__main__":
  main()
