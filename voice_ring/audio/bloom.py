"""Bloom filter used only as a prefilter for known background hashes.

Parameters from the reference: 1,000,000 hash capacity, 16 bits/item, k=7.
Hash derivation: Kirsch-Mitzenmacher double hashing with splitmix64. The file
format intentionally matches the Java implementation (big-endian fields).
"""

from __future__ import annotations

import os
import struct
import threading
from pathlib import Path

MAGIC = 0x4A53424C  # 'JSBL'
VERSION = 1
XOR_CONST = 0xA5A5A5A5A5A5A5A5
MASK64 = (1 << 64) - 1


def _mix(x: int) -> int:
    x = (x + 0x9E3779B97F4A7C15) & MASK64
    z = x
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK64
    return (z ^ (z >> 31)) & MASK64


class BloomFilter:
    def __init__(
        self,
        capacity: int = 1_000_000,
        bits_per_item: int = 16,
        k: int = 7,
    ) -> None:
        if capacity <= 0:
            raise ValueError("capacity <= 0")
        if bits_per_item <= 0 or bits_per_item > 64:
            raise ValueError("bits_per_item out of range")
        if k <= 0 or k > 16:
            raise ValueError("k out of range")
        m_bits = capacity * bits_per_item
        self.capacity = int(capacity)
        self.bits_per_item = int(bits_per_item)
        self.k = int(k)
        self.m_bits = int(m_bits)
        self.n_inserted = 0
        self._bits = bytearray((self.m_bits + 7) // 8)
        self._lock = threading.RLock()

    def _positions(self, key: int):
        h1 = _mix(int(key) & MASK64)
        h2 = _mix((int(key) ^ XOR_CONST) & MASK64) | 1
        a = h1 % self.m_bits
        b = h2 % self.m_bits
        return ((a + i * b) % self.m_bits for i in range(self.k))

    def add(self, key: int) -> None:
        with self._lock:
            for pos in self._positions(key):
                self._bits[pos >> 3] |= 1 << (pos & 7)
            self.n_inserted += 1

    def add_all(self, keys: tuple[int, ...] | list[int]) -> None:
        with self._lock:
            for key in keys:
                for pos in self._positions(key):
                    self._bits[pos >> 3] |= 1 << (pos & 7)
            self.n_inserted += len(keys)

    def might_contain(self, key: int) -> bool:
        with self._lock:
            for pos in self._positions(key):
                if not (self._bits[pos >> 3] & (1 << (pos & 7))):
                    return False
            return True

    def hit_count(self, keys: tuple[int, ...] | list[int]) -> int:
        if not keys:
            return 0
        with self._lock:
            count = 0
            for key in keys:
                if all(
                    self._bits[pos >> 3] & (1 << (pos & 7))
                    for pos in self._positions(key)
                ):
                    count += 1
            return count

    def hit_ratio(self, keys: tuple[int, ...] | list[int]) -> float:
        if not keys:
            return 0.0
        return self.hit_count(keys) / len(keys)

    @property
    def remaining(self) -> int:
        return max(0, self.capacity - self.n_inserted)

    @property
    def is_full(self) -> bool:
        return self.n_inserted >= self.capacity

    def fill_ratio(self) -> float:
        with self._lock:
            ones = sum(int(b).bit_count() for b in self._bits)
            return ones / self.m_bits if self.m_bits else 0.0

    def fpr_theory(self) -> float:
        if self.m_bits <= 0:
            return 0.0
        p = 1.0 - pow(2.718281828459045, -self.k * self.n_inserted / self.m_bits)
        return pow(p, self.k)

    def reset(self) -> None:
        with self._lock:
            self._bits = bytearray((self.m_bits + 7) // 8)
            self.n_inserted = 0

    def snapshot_bytes(self) -> bytes:
        with self._lock:
            body = bytes(self._bits)
            header = struct.pack(
                ">IIIIIIQI",
                MAGIC,
                VERSION,
                self.capacity,
                self.bits_per_item,
                self.k,
                self.m_bits,
                self.n_inserted,
                len(body),
            )
            return header + body

    @classmethod
    def from_bytes(cls, data: bytes) -> "BloomFilter":
        header_len = struct.calcsize(">IIIIIIQI")
        if len(data) < header_len:
            raise ValueError("bloom file too short")
        (
            magic,
            version,
            capacity,
            bits_per_item,
            k,
            m_bits,
            n_inserted,
            length,
        ) = struct.unpack(">IIIIIIQI", data[:header_len])
        if magic != MAGIC or version != VERSION:
            raise ValueError("bad bloom magic/version")
        if capacity <= 0 or bits_per_item <= 0 or k <= 0 or k > 16 or m_bits <= 0:
            raise ValueError("bad bloom parameters")
        if capacity * bits_per_item != m_bits:
            raise ValueError("inconsistent bloom size")
        expected = (m_bits + 7) // 8
        if length != expected or len(data) != header_len + expected:
            raise ValueError("bad bloom body length")
        obj = cls(capacity, bits_per_item, k)
        obj.n_inserted = int(n_inserted)
        obj._bits = bytearray(data[header_len:])
        return obj

    @classmethod
    def load_or_new(
        cls,
        path: Path,
        capacity: int = 1_000_000,
        bits_per_item: int = 16,
        k: int = 7,
    ) -> tuple["BloomFilter", str | None]:
        fresh = cls(capacity, bits_per_item, k)
        if not path.is_file():
            return fresh, None
        try:
            loaded = cls.from_bytes(path.read_bytes())
            return loaded, None
        except Exception as exc:  # noqa: BLE001 - corrupt files must rebuild
            return fresh, f"Bloom 文件损坏，已重建：{exc}"

    def save(self, path: Path) -> bool:
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_name(path.name + ".tmp")
            with open(tmp, "wb") as fp:
                fp.write(self.snapshot_bytes())
                fp.flush()
                os.fsync(fp.fileno())
            os.replace(tmp, path)
            return True
        except OSError:
            return False
