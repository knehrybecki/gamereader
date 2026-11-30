"""Odczyt polskich nagrań z lokalnej paczki GameReadera 2.0."""

import json
import re
import subprocess
import unicodedata
import zipfile
from collections import Counter, defaultdict
from difflib import SequenceMatcher
from functools import lru_cache


def subtitle_key(text):
    letters = unicodedata.normalize("NFKD", text.lower().replace("ł", "l"))
    letters = "".join(ch for ch in letters if not unicodedata.combining(ch))
    return " ".join(re.findall(r"[a-z0-9]+", letters))


class GameReaderVoicePack:
    def __init__(self, path):
        self.archive = zipfile.ZipFile(path)
        try:
            manifest = self._read_json("manifest.json", 64_000)
            if not isinstance(manifest, dict) or manifest.get("name") != "Grand Theft Auto VI":
                raise ValueError("Paczka GameReadera nie jest dla GTA VI")
            self.version = manifest.get("version", "")
            by_id = {}
            for member in self.archive.infolist():
                folder, _, filename = member.filename.rpartition("/")
                stem, _, suffix = filename.rpartition(".")
                if folder == "audio" and suffix.lower() in {"opus", "ogg", "wav", "mp3"}:
                    if 0 < member.file_size <= 2_000_000:
                        by_id[stem] = member
            self.entries = {}
            self.words = defaultdict(list)
            subtitles = self._read_json("subtitles.json", 96_000_000)
            if not isinstance(subtitles, dict) or not isinstance(subtitles.get("entries"), list):
                raise ValueError("Paczka GameReadera ma nieprawidłowy spis napisów")
            for row in subtitles["entries"]:
                if not isinstance(row, dict):
                    continue
                clip = by_id.get(str(row.get("id")))
                text = row.get("text_pl") or row.get("text")
                if clip is None or not isinstance(text, str) or not text.strip():
                    continue
                for variant in (text, row.get("text"), row.get("text_en")):
                    if not isinstance(variant, str):
                        continue
                    key = subtitle_key(variant)
                    if len(key) < 3 or key in self.entries:
                        continue
                    self.entries[key] = (text, clip)
                    if len(key) >= 16:
                        for word in set(key.split()):
                            if len(word) >= 4:
                                self.words[word].append(key)
            if not self.entries:
                raise ValueError("Paczka GameReadera nie ma dopasowanych napisów i nagrań")
        except BaseException:
            self.archive.close()
            raise

    def _read_json(self, name, limit):
        member = self.archive.getinfo(name)
        if member.file_size > limit:
            raise ValueError(f"Plik {name} przekracza limit odczytu")
        return json.loads(self.archive.read(member))

    def match(self, text, *, fuzzy=True):
        key = subtitle_key(text)
        return self._match_key(key) if fuzzy else self.entries.get(key)

    @lru_cache(maxsize=256)
    def _match_key(self, key):
        exact = self.entries.get(key)
        if exact is not None or len(key) < 16:
            return exact
        buckets = sorted(
            (bucket for word in set(key.split())
             if (bucket := self.words.get(word)) and len(bucket) <= 3000),
            key=len,
        )
        if not buckets:
            return None
        candidates = Counter(candidate for bucket in buckets[:4] for candidate in bucket
                             if abs(len(candidate) - len(key)) <= max(3, len(key) * 0.18))
        best_key, best, next_best = None, 0.0, 0.0
        for candidate, _votes in candidates.most_common(120):
            score = SequenceMatcher(None, key, candidate, autojunk=False).ratio()
            if score > best:
                best_key, best, next_best = candidate, score, best
            elif score > next_best:
                next_best = score
        threshold = 0.92 if len(key) < 25 else 0.88
        if best < threshold or best - next_best < 0.035:
            return None
        return self.entries[best_key]

    def render(self, clip, destination, *, ffmpeg, volume, process_options):
        """Dekodowanie jednego nagrania do PCM używanego przez odtwarzacz LiveDub."""
        result = subprocess.run(
            [ffmpeg, "-nostdin", "-v", "error", "-y", "-i", "pipe:0",
             "-vn", "-af", f"volume={volume:.3f}", "-ar", "44100", "-ac", "1",
             "-c:a", "pcm_s16le", str(destination)],
            input=self.archive.read(clip), capture_output=True, timeout=5, **process_options,
        )
        return result.returncode == 0 and destination.is_file() and destination.stat().st_size > 64
