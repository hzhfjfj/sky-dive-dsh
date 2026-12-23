"""Background-noise library and online gate.

Decision table (from the vra skill):
  has_speech == True                                  -> pass (always)
  has_speech == False and exact background match      -> drop current segment
  has_speech == False and no match / Bloom unseen     -> pass (new environment)

The Bloom filter is a prefilter only. Final dropping is determined by
"no speech + exact match".
"""

from __future__ import annotations

import os
import struct
import threading
from dataclasses import dataclass
from pathlib import Path

from .. import config
from .bloom import BloomFilter
from .fingerprint import NoiseSignature, extract_pcm16

LIBRARY_MAGIC = 0x4A534C42  # 'JSLB'
LIBRARY_VERSION = 1
LIB_VERSION = "vra-py-1"

BLOOM_CAPACITY = 1_000_000
BLOOM_BITS_PER_ITEM = 16
BLOOM_K = 7
BLOOM_PREFILTER_MIN_RATIO = 0.20

PROFILE_MATCH_COS = 0.90
HASH_JACCARD_MIN = 0.45
HASH_SHARED_MIN = 4

RMS_MIN = config.NOISE_RMS_MIN
PEAK_MAX = 0.60
ENROLL_MIN_MS = config.NOISE_ENROLL_MIN_MS
MAX_ENTRIES = config.NOISE_MAX_ENTRIES
COOLDOWN_MS = config.NOISE_COOLDOWN_MS


@dataclass(frozen=True)
class NoiseEntry:
    profile: tuple[float, ...]
    hashes: tuple[int, ...]


@dataclass(frozen=True)
class Probe:
    signature: NoiseSignature
    bloom_hits: int
    bloom_hit_ratio: float
    bloom_seen: bool
    best_cos: float
    best_jaccard: float
    best_shared: int
    matched: bool
    match_how: str

    @property
    def base(self) -> str:
        f = self.signature
        return (
            f"rms={f.rms:.4f} peak={f.peak:.2f} "
            f"Bloom={self.bloom_hits}/{len(f.hashes)}({self.bloom_hit_ratio * 100:.0f}%) "
            f"轮廓cos={self.best_cos:.3f} Jaccard={self.best_jaccard:.2f} "
            f"shared={self.best_shared}"
        )

    def describe(self) -> str:
        return self.base


@dataclass(frozen=True)
class Decision:
    drop: bool
    known: bool
    enrolled: bool
    reason: str
    probe: Probe


def matches(cos: float, jaccard: float, shared: int) -> bool:
    return cos >= PROFILE_MATCH_COS or (
        jaccard >= HASH_JACCARD_MIN and shared >= HASH_SHARED_MIN
    )


def _dot(a: tuple[float, ...], b: tuple[float, ...]) -> float:
    if len(a) != len(b):
        return 0.0
    return float(sum(x * y for x, y in zip(a, b)))


class BackgroundLibrary:
    """Persistent background entries + Bloom filter.

    Layout in the data directory:
      version.txt  library version; a mismatch clears the whole library
      bloom.bin    Java-compatible Bloom state
      library.bin  Java-compatible entries (24 floats + hash list)
    """

    def __init__(
        self,
        directory: Path,
        *,
        bloom_capacity: int = BLOOM_CAPACITY,
        bloom_bits_per_item: int = BLOOM_BITS_PER_ITEM,
        bloom_k: int = BLOOM_K,
        max_entries: int = MAX_ENTRIES,
        rms_min: float = RMS_MIN,
        enroll_min_ms: int = ENROLL_MIN_MS,
        cooldown_ms: int = COOLDOWN_MS,
    ) -> None:
        self.dir = Path(directory)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.bloom_file = self.dir / "bloom.bin"
        self.library_file = self.dir / "library.bin"
        self.version_file = self.dir / "version.txt"
        self.max_entries = int(max_entries)
        self.rms_min = float(rms_min)
        self.enroll_min_ms = int(enroll_min_ms)
        self.cooldown_ms = int(cooldown_ms)
        self._lock = threading.RLock()
        self._last_error = ""

        self.bloom, bloom_error = BloomFilter.load_or_new(
            self.bloom_file, bloom_capacity, bloom_bits_per_item, bloom_k
        )
        if bloom_error:
            self._last_error = bloom_error
        self.entries: list[NoiseEntry] = []
        try:
            self.entries = self._load_library()
        except Exception as exc:  # noqa: BLE001 - corrupt library must rebuild
            self._last_error = (self._last_error + "；" if self._last_error else "") + (
                f"环境音库加载失败，已重建：{exc}"
            )
        self._ensure_version()

    # ------------------------------------------------------------------ properties
    def take_error(self) -> str:
        with self._lock:
            value = self._last_error
            self._last_error = ""
            return value

    @property
    def entry_count(self) -> int:
        with self._lock:
            return len(self.entries)

    def describe(self) -> str:
        with self._lock:
            return (
                f"环境音库({LIB_VERSION})：Bloom {self.bloom.capacity}条/"
                f"{self.bloom.m_bits}位 k={self.bloom.k} 已入库哈希"
                f"{self.bloom.n_inserted} 填充{self.bloom.fill_ratio() * 100:.1f}% "
                f"理论误判{self.bloom.fpr_theory() * 100:.3f}%；背景条目"
                f"{len(self.entries)}个（匹配 cos>={PROFILE_MATCH_COS:.2f} 或 "
                f"Jaccard>={HASH_JACCARD_MIN:.2f}&shared>={HASH_SHARED_MIN}；"
                f"Bloom预筛>={BLOOM_PREFILTER_MIN_RATIO * 100:.0f}%）"
            )

    # ------------------------------------------------------------------ matching
    def probe(self, pcm: bytes, sample_rate: int = 16_000) -> Probe:
        with self._lock:
            signature = extract_pcm16(pcm, sample_rate)
            hashes = signature.hashes
            hits = self.bloom.hit_count(hashes)
            hit_ratio = hits / len(hashes) if hashes else 0.0
            bloom_seen = (not hashes) or hit_ratio >= BLOOM_PREFILTER_MIN_RATIO

            best_cos = 0.0
            best_jaccard = 0.0
            best_shared = 0
            matched = False
            match_how = "-"

            if bloom_seen and self.entries:
                log_cos = -1.0
                log_jaccard = 0.0
                log_shared = 0
                match_cos = -1.0
                match_jaccard = 0.0
                match_shared = 0
                hash_set = set(hashes)
                for entry in self.entries:
                    cos = _dot(signature.profile, entry.profile)
                    shared_set = hash_set.intersection(entry.hashes)
                    shared = len(shared_set)
                    union = len(hashes) + len(entry.hashes) - shared
                    jaccard = shared / union if union > 0 else 0.0
                    if cos > log_cos:
                        log_cos = cos
                        log_jaccard = jaccard
                        log_shared = shared
                    ok_cos = cos >= PROFILE_MATCH_COS
                    ok_jaccard = jaccard >= HASH_JACCARD_MIN and shared >= HASH_SHARED_MIN
                    if matches(cos, jaccard, shared):
                        matched = True
                        if cos > match_cos:
                            match_cos = cos
                            match_jaccard = jaccard
                            match_shared = shared
                            if ok_cos and ok_jaccard:
                                match_how = "轮廓+Jaccard"
                            elif ok_cos:
                                match_how = "轮廓"
                            else:
                                match_how = "Jaccard"
                if matched:
                    best_cos, best_jaccard, best_shared = (
                        match_cos,
                        match_jaccard,
                        match_shared,
                    )
                else:
                    best_cos = max(0.0, log_cos)
                    best_jaccard = log_jaccard
                    best_shared = log_shared

            return Probe(
                signature=signature,
                bloom_hits=hits,
                bloom_hit_ratio=hit_ratio,
                bloom_seen=bloom_seen,
                best_cos=best_cos,
                best_jaccard=best_jaccard,
                best_shared=best_shared,
                matched=matched,
                match_how=match_how,
            )

    def evaluate_pre(self, probe: Probe, has_speech: bool, speech_ms: int) -> Decision:
        if speech_ms < 0:
            speech_text = "人声检测不可用(按有人声处理)"
        elif has_speech:
            speech_text = f"检测到人声{speech_ms}ms"
        else:
            speech_text = f"未检测到人声({speech_ms}ms)"
        if has_speech:
            reason = (
                f"环境音过滤：{speech_text}，先交 ASR 判断（{probe.base}）"
            )
            return Decision(False, probe.matched, False, reason, probe)
        if probe.matched:
            reason = (
                f"环境音过滤：命中已知背景音（{probe.match_how}；{probe.base}；"
                f"{speech_text}），忽略"
            )
            return Decision(True, True, False, reason, probe)
        if not probe.bloom_seen:
            reason = (
                f"环境音过滤：Bloom 预筛未见（命中率<"
                f"{round(BLOOM_PREFILTER_MIN_RATIO * 100)}%，判新背景；{probe.base}；"
                f"{speech_text}），交 ASR 判断"
            )
            return Decision(False, False, False, reason, probe)
        reason = (
            f"环境音过滤：Bloom 预筛可见但未匹配已知背景（{probe.base}；"
            f"{speech_text}），交 ASR 判断"
        )
        return Decision(False, False, False, reason, probe)

    # ------------------------------------------------------------------ learning
    def learn_background(
        self,
        probe: Probe,
        has_speech: bool,
        duration_ms: int,
        *,
        since_speech_ms: float | None = None,
    ) -> Decision:
        """Enroll a no-speech window if it is a new, loud-enough environment."""
        with self._lock:
            if has_speech:
                reason = f"环境音学习：检测到人声，不建档（{probe.base}）"
                return Decision(False, False, False, reason, probe)
            if probe.matched:
                reason = (
                    f"环境音学习：已知背景音，不重复建档（{probe.match_how}；{probe.base}）"
                )
                return Decision(True, True, False, reason, probe)
            if since_speech_ms is not None and since_speech_ms < self.cooldown_ms:
                reason = (
                    f"环境音学习：人声后冷却期不足"
                    f"（{since_speech_ms:.0f}ms < {self.cooldown_ms}ms），不建档"
                )
                return Decision(False, False, False, reason, probe)
            if probe.signature.rms < self.rms_min:
                reason = (
                    f"环境音学习：太安静（rms={probe.signature.rms:.4f} < "
                    f"{self.rms_min:.4f}），不建档（{probe.base}）"
                )
                return Decision(False, False, False, reason, probe)
            if probe.signature.peak > PEAK_MAX:
                reason = (
                    f"环境音学习：瞬态太响（peak={probe.signature.peak:.2f} > "
                    f"{PEAK_MAX:.2f}），不建档（{probe.base}）"
                )
                return Decision(False, False, False, reason, probe)
            if duration_ms < self.enroll_min_ms:
                reason = (
                    f"环境音学习：窗口太短（{duration_ms}ms < {self.enroll_min_ms}ms），"
                    f"不建档（{probe.base}）"
                )
                return Decision(False, False, False, reason, probe)
            if len(self.entries) >= self.max_entries:
                reason = (
                    f"环境音学习：背景库已满（{self.max_entries} 条），不再自动建档；"
                    "可清空环境音库重来"
                )
                return Decision(False, False, False, reason, probe)

            self.entries.append(
                NoiseEntry(
                    profile=probe.signature.profile,
                    hashes=probe.signature.hashes,
                )
            )
            added_hashes = 0
            if not self.bloom.is_full:
                room = self.bloom.remaining
                keys = probe.signature.hashes[:room]
                if keys:
                    self.bloom.add_all(keys)
                    added_hashes = len(keys)
            save_ok = self.save_all()
            reason = (
                f"环境音学习：新背景音已建档（{probe.base}；背景条目+1 "
                f"Bloom+{added_hashes}；Bloom 预筛={probe.bloom_hit_ratio * 100:.0f}%）"
            )
            if not save_ok:
                reason += "；保存失败"
            return Decision(True, False, True, reason, probe)

    # ------------------------------------------------------------------ persistence
    def save_all(self) -> bool:
        with self._lock:
            ok = True
            if not self.bloom.save(self.bloom_file):
                ok = False
                self._last_error = "Bloom 保存失败"
            if not self._save_library():
                ok = False
                self._last_error = (
                    self._last_error + "；" if self._last_error else ""
                ) + "环境音库保存失败"
            return ok

    def reset_all(self) -> None:
        """Clear Bloom, entries and on-disk files."""
        with self._lock:
            self.bloom.reset()
            self.entries.clear()
            try:
                for path in (self.bloom_file, self.library_file):
                    try:
                        path.unlink()
                    except FileNotFoundError:
                        pass
                for tmp in (
                    self.bloom_file.with_name(self.bloom_file.name + ".tmp"),
                    self.library_file.with_name(self.library_file.name + ".tmp"),
                ):
                    try:
                        tmp.unlink()
                    except FileNotFoundError:
                        pass
                self._write_version()
                self._last_error = ""
            except OSError as exc:
                self._last_error = f"重置文件失败: {exc}"

    def _ensure_version(self) -> None:
        current = ""
        try:
            if self.version_file.is_file():
                current = self.version_file.read_text(encoding="utf-8").strip()
        except OSError:
            current = ""
        if current == LIB_VERSION:
            return
        had_data = self.bloom.n_inserted > 0 or bool(self.entries)
        self.bloom.reset()
        self.entries.clear()
        try:
            for path in (self.bloom_file, self.library_file, self.dir / "profiles.bin"):
                try:
                    path.unlink()
                except FileNotFoundError:
                    pass
            self._write_version()
        except OSError as exc:
            self._last_error = (
                self._last_error + "；" if self._last_error else ""
            ) + f"环境音库升级清理失败: {exc}"
        if had_data:
            note = f"检测到旧版环境音库，已自动清空并升级到 {LIB_VERSION}"
            self._last_error = (
                self._last_error + "；" if self._last_error else ""
            ) + note

    def _write_version(self) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        self.version_file.write_text(LIB_VERSION, encoding="utf-8")

    def _load_library(self) -> list[NoiseEntry]:
        if not self.library_file.is_file():
            return []
        data = self.library_file.read_bytes()
        offset = 0
        if len(data) < 12:
            raise ValueError("library file too short")
        magic, version, count = struct.unpack_from(">III", data, offset)
        offset += 12
        if magic != LIBRARY_MAGIC or version != LIBRARY_VERSION:
            raise ValueError("bad library magic/version")
        if count < 0 or count > 4096:
            raise ValueError("bad entry count")
        entries: list[NoiseEntry] = []
        for _ in range(count):
            if offset + 24 * 4 + 4 > len(data):
                raise ValueError("truncated entry")
            profile = struct.unpack_from(">24f", data, offset)
            offset += 24 * 4
            (hash_count,) = struct.unpack_from(">i", data, offset)
            offset += 4
            if hash_count < 0 or hash_count > 1024:
                raise ValueError("bad hash count")
            if offset + hash_count * 8 > len(data):
                raise ValueError("truncated hashes")
            hashes = struct.unpack_from(f">{hash_count}q", data, offset) if hash_count else ()
            offset += hash_count * 8
            entries.append(NoiseEntry(profile=tuple(profile), hashes=tuple(hashes)))
        if offset != len(data):
            raise ValueError("trailing bytes in library file")
        return entries

    def _save_library(self) -> bool:
        with self._lock:
            try:
                self.dir.mkdir(parents=True, exist_ok=True)
                tmp = self.library_file.with_name(self.library_file.name + ".tmp")
                with open(tmp, "wb") as fp:
                    fp.write(struct.pack(">III", LIBRARY_MAGIC, LIBRARY_VERSION, len(self.entries)))
                    for entry in self.entries:
                        fp.write(struct.pack(">24f", *entry.profile))
                        fp.write(struct.pack(">i", len(entry.hashes)))
                        if entry.hashes:
                            fp.write(struct.pack(f">{len(entry.hashes)}q", *entry.hashes))
                    fp.flush()
                    os.fsync(fp.fileno())
                os.replace(tmp, self.library_file)
                return True
            except OSError:
                return False

    # ------------------------------------------------------------------ testing helpers
    def add_noise_signature(self, signature: NoiseSignature) -> None:
        """Inject a signature as a known entry (used by deterministic tests)."""
        with self._lock:
            self.entries.append(NoiseEntry(signature.profile, signature.hashes))
            keys = signature.hashes[: self.bloom.remaining]
            if keys:
                self.bloom.add_all(keys)
