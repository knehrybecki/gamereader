import json
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gamereader_engine import Engine
from gamereader_voice_pack import GameReaderVoicePack


class GameReaderVoicePackTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = Path(directory.name) / "sample.zip"
        with zipfile.ZipFile(path, "w") as archive:
            archive.writestr("manifest.json", json.dumps({"name": "Grand Theft Auto VI", "version": "test"}))
            archive.writestr("subtitles.json", json.dumps({"entries": [
                {"id": "clip", "text": "Zostaw żółtą książkę na półce.", "text_en": "Leave the yellow book on the shelf."},
                {"id": "missing", "text": "Wpis bez nagrania."},
            ]}))
            archive.writestr("audio/clip.opus", b"example")
        self.pack = GameReaderVoicePack(path)
        self.addCleanup(self.pack.archive.close)

    def test_polish_ocr_variants_and_english_find_the_same_polish_recording(self):
        exact = self.pack.match("ZOSTAW zolta książke na połce")
        self.assertEqual(exact[0], "Zostaw żółtą książkę na półce.")
        self.assertEqual(exact[1].filename, "audio/clip.opus")
        self.assertEqual(self.pack.match("Zostaw żółtą ksiązke na połee"), exact)
        self.assertEqual(self.pack.match("Leave the yellow book on the shelf."), exact)
        self.assertIsNone(self.pack.match("Wpis bez nagrania."))
        self.assertIsNone(self.pack.match("Zapisz grę na dysku."))

    def test_combined_ocr_caption_can_require_exact_match(self):
        self.assertIsNone(self.pack.match("Zostaw żółtą książkę na półce. Tak.", fuzzy=False))

    def test_ready_parts_preserves_a_recording_and_can_synthesize_an_unmatched_part(self):
        engine = Engine.__new__(Engine)
        engine._pop_ready = lambda *_args: None
        engine._plan_line = lambda text, *_args: (text, [(text, "calm")], 0.0, 1.0)
        recorded = Path("clip.wav")
        text, segments, _styles, paths = engine._ready_parts(
            ["Witaj.", "Do zobaczenia."], False,
            recordings={"Do zobaczenia.": ("Do zobaczenia jutro.", recorded)},
        )
        self.assertEqual(text, "Witaj. Do zobaczenia jutro.")
        self.assertEqual(len(segments), 2)
        self.assertEqual(paths, [None, recorded])
