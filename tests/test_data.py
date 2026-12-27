"""Building the benchmark data from raw recordings, on tiny made-up files in the official formats."""
import struct
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from data import _nmnist_files, prepare_dvs128, read_aedat


def aedat(events, drop=()):
    """One polarity packet and one packet of another kind. Dropped events carry a cleared valid bit."""
    words = [(x << 17 | y << 2 | p << 1 | (i not in drop), t) for i, (x, y, p, t) in enumerate(events)]
    body = b"".join(struct.pack("<II", *w) for w in words)
    other = struct.pack("<HH6I", 0, 1, 8, 4, 0, 1, 1, 1) + bytes(8)
    return (b"#!AER-DAT3.1\r\n#!END-HEADER\r\n" + other
            + struct.pack("<HH6I", 1, 1, 8, 4, 0, len(events), len(events), len(events) - len(drop)) + body)


class TestBuildData(unittest.TestCase):
    def test_aedat_events_are_decoded_sorted_and_invalid_ones_skipped(self):
        content = aedat([(5, 7, 1, 300), (127, 0, 0, 100), (9, 9, 1, 200)], drop={2})
        x, y, polarity, time = read_aedat(content)
        self.assertEqual([a.tolist() for a in (x, y, polarity, time)], [[127, 5], [0, 7], [0, 1], [100, 300]])

    def test_dvs_gestures_are_cut_binned_and_split_by_person(self):
        events = [(0, 0, 0, 999), (2, 4, 1, 1000), (3, 5, 1, 1099), (127, 127, 0, 1999), (0, 0, 0, 2000)]
        with tempfile.TemporaryDirectory() as folder:
            raw = Path(folder) / "anything/DvsGesture"
            raw.mkdir(parents=True)
            for person in (2, 4, 24):
                (raw / f"user{person:02d}_led.aedat").write_bytes(aedat(events))
                (raw / f"user{person:02d}_led_labels.csv").write_text("class,startTime_usec,endTime_usec\n3,1000,2000\n")
            (raw / "trials_to_train.txt").write_text("user02_led.aedat\nuser04_led.aedat\n")
            (raw / "trials_to_test.txt").write_text("user24_led.aedat\n\n")
            prepare_dvs128(Path(folder), Path(folder) / "out")
            prepare_dvs128(Path(folder), Path(folder) / "out", 16)
            with np.load(Path(folder) / "out/dvs128.npz") as data:
                counts, labels, parts = data["counts"], data["y"], data["part"]
            with np.load(Path(folder) / "out/dvs128_16.npz") as data:
                finer = data["counts"]
        self.assertEqual(parts.tolist(), ["fit", "val", "test"])
        self.assertEqual(labels.tolist(), [2, 2, 2])
        clip = counts[0].reshape(10, 64, 64, 2)
        # Events before the start or at the stop time do not belong to the gesture.
        self.assertEqual((clip.sum(), clip[0, 2, 1, 1], clip[9, 63, 63, 0]), (3, 2, 1))
        clip = finer[0].reshape(16, 64, 64, 2)
        self.assertEqual((clip.sum(), clip[0, 2, 1, 1], clip[1, 2, 1, 1], clip[15, 63, 63, 0]), (3, 1, 1, 1))

    def test_nmnist_reads_the_same_from_the_archive_and_from_an_unpacked_folder(self):
        with tempfile.TemporaryDirectory() as folder:
            packed, unpacked = Path(folder) / "packed", Path(folder) / "unpacked"
            packed.mkdir()
            with zipfile.ZipFile(packed / "Train.zip", "w") as bundle:
                for name in ("Train/7/00003.bin", "Train/0/00010.bin", "Train/0/00002.bin"):
                    bundle.writestr(name, name)
            with zipfile.ZipFile(packed / "Train.zip") as bundle:
                bundle.extractall(unpacked / "Train")
            for root in (packed, unpacked):
                files = [(label, read()) for label, read in _nmnist_files(root, "Train")]
                self.assertEqual(files, [(0, b"Train/0/00002.bin"), (0, b"Train/0/00010.bin"), (7, b"Train/7/00003.bin")])
                self.assertEqual(_nmnist_files(root, "Test"), [])


if __name__ == "__main__":
    unittest.main()
