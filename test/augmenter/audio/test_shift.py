import unittest
import os
import numpy as np
from dotenv import load_dotenv

import nlpaug.augmenter.audio as naa
from nlpaug.util import AudioLoader


class TestShiftDirection(unittest.TestCase):
    def test_explicit_direction(self):
        samples = np.array([1, 2, 3, 4], dtype=np.float32)
        for direction, expected in [('left', [3, 4, 0, 0]), ('right', [0, 0, 1, 2])]:
            with self.subTest(direction=direction):
                aug = naa.ShiftAug(sampling_rate=8, duration=0.25, direction=direction)
                np.testing.assert_array_equal(aug.substitute(samples), expected)

    def test_subsample_shift(self):
        samples = np.array([1, 2, 3, 4], dtype=np.float32)
        for duration in (0, 0.1):
            with self.subTest(duration=duration):
                aug = naa.ShiftAug(sampling_rate=8, duration=duration)
                np.testing.assert_array_equal(aug.substitute(samples), samples)


class TestShift(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        env_config_path = os.path.abspath(os.path.join(
            os.path.dirname(__file__), '..', '..', '..', '.env'))
        load_dotenv(env_config_path)
        # https://freewavesamples.com/yamaha-v50-rock-beat-120-bpm
        cls.sample_wav_file = os.path.join(
            os.environ.get("TEST_DIR"), 'res', 'audio', 'Yamaha-V50-Rock-Beat-120bpm.wav'
        )
        cls.audio, cls.sampling_rate = AudioLoader.load_audio(cls.sample_wav_file)

    def test_substitute(self):
        audio, sampling_rate = AudioLoader.load_audio(self.sample_wav_file)

        aug = naa.ShiftAug(sampling_rate, duration=0.5)
        augmented_data = aug.augment(self.audio)
        augmented_audio = augmented_data[0]

        self.assertFalse(np.array_equal(audio, augmented_audio))
        self.assertTrue(len(audio), len(augmented_audio))
