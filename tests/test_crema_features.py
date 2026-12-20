"""Offline checks for CREMA-D preprocessing, with no media, models or accelerator."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
from scipy.io import wavfile

from experiment.crema import extract
from experiment.crema.audio import SAMPLES, waveform
from experiment.crema.video import VideoExtractor, sample_indices


class CremaAudioTests(unittest.TestCase):
    def test_mono_pcm_and_short_clip_repetition(self):
        stereo = np.array([[-32768, 0], [16384, 16384]], dtype=np.int16)
        wave = waveform(stereo)
        self.assertEqual(wave.dtype, np.float32)
        np.testing.assert_array_equal(wave, np.tile([-.5, .5], 24000))

    def test_resample_before_repeating_and_truncate_long_clip(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "mono.wav"
            wavfile.write(path, 8000, np.arange(8000, dtype=np.int16))
            wave = waveform(path)
        self.assertEqual(len(wave), 48000)
        np.testing.assert_array_equal(wave[:16000], wave[16000:32000])
        np.testing.assert_array_equal(wave[:16000], wave[32000:])
        self.assertAlmostEqual(float(wave[8000]), 4000 / 32768, places=3)
        long = np.arange(SAMPLES + 5, dtype=np.float32)
        np.testing.assert_array_equal(waveform(long), long[:48000])

    def test_invalid_samples(self):
        for invalid in ([], [np.nan], [np.inf], np.zeros((2, 2, 2)), np.zeros(2, np.uint16)):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                waveform(invalid)


def fake_video(count, detections):
    # Encode the original frame index in the red channel of each BGR frame.
    frames = [np.full((2, 2, 3), [10, 20, i], dtype=np.uint8) for i in range(count)]
    model = object.__new__(VideoExtractor)
    model.cv = SimpleNamespace(COLOR_BGR2RGB=0, cvtColor=lambda x, code: x[:, :, ::-1],
                               resize=lambda x, size: x)
    model._decode = Mock(return_value=frames)
    model._detect = Mock(side_effect=detections)
    return model


class CremaVideoTests(unittest.TestCase):
    def test_equidistant_frames(self):
        self.assertEqual(sample_indices(67), [0, 13, 26, 40, 53, 66])
        with self.assertRaises(ValueError):
            sample_indices(5)

    def test_reuse_nearest_box_including_ties_but_keep_original_pixels(self):
        first, second = ([0, 0, 2, 2], .8), ([0, 0, 2, 2], .95)
        model = fake_video(6, [None, first, None, second, None, None])
        x, audit = model._sample("example.flv")
        self.assertEqual(audit["box_sources"], [1, 1, 1, 3, 3, 3])
        self.assertEqual((audit["detected"], audit["reused"]), (2, 4))
        self.assertEqual(audit["scores"], [None, .8, None, .95, None, None])
        self.assertEqual(x.dtype, np.float32)
        np.testing.assert_allclose(x[:, 0, 0, 0], (np.arange(6) / 255. - .485) / .229, rtol=1e-6)

    def test_all_sampled_frames_missed(self):
        model = fake_video(7, [None] * 6 + [([0, 0, 2, 2], .9)])
        _, audit = model._sample("example.flv")
        self.assertEqual(audit["indices"], [0, 1, 2, 4, 5, 6])
        self.assertEqual(audit["box_sources"], [3] * 6)
        self.assertEqual((audit["detected"], audit["reused"]), (0, 6))
        with self.assertRaisesRegex(ValueError, "no face"):
            fake_video(7, [None] * 7)._sample("example.flv")


class CremaCacheTests(unittest.TestCase):
    def test_reject_reordered_clips_or_corrupt_features(self):
        with TemporaryDirectory() as tmp, patch.object(extract, "ROOT", Path(tmp)):
            rows = [{"clip": "first"}, {"clip": "second"}]
            array, _ = extract.paths("video", 0)
            array.parent.mkdir(parents=True)
            features = np.ones((2, 6, 1280), dtype=np.float32)
            extract.save("video", 0, rows, features, [])
            np.testing.assert_array_equal(extract.check("video", 0, rows), features)
            with self.assertRaises(ValueError):
                extract.check("video", 0, rows[::-1])
            np.save(array, -features)
            with self.assertRaises(ValueError):
                extract.check("video", 0, rows)
