import unittest

import numpy as np

from hit_finding.effects import (
    OUTCOMES,
    describe_notes,
    measure_effects,
    quick_repeats_found,
)
from pad_hits.hits import Hit


class EffectsTest(unittest.TestCase):
    def test_describes_each_note(self):
        # Two notes 10 ms apart are one strike. Key 60 comes back after exactly 0.1 s, then 1 s.
        played = [Hit(10, 60, 20), Hit(10.01, 64, 40), Hit(10.1, 60, 60), Hit(11.1, 60, 80)]
        notes = describe_notes([Hit(0, 62, 1), *played, Hit(20, 60, 20)])
        speed = 3 / 5 / 4
        expected = [[1, speed, 0], [2, speed, 0], [3, speed, 1], [4, speed, 0]]
        np.testing.assert_allclose(notes[1:5], expected)

    def test_a_quick_repeat_comes_after_0_1_to_a_sixth_of_a_second(self):
        played = [Hit(time, 60, 64) for time in (0, 1, 1.099, 2, 2.166, 3, 3.167)]
        repeats = describe_notes(played)[:, 2]
        np.testing.assert_array_equal(repeats, [0, 0, np.nan, 0, 1, 0, 0])

    def test_the_speed_is_the_same_at_both_ends_of_a_steady_recording(self):
        played = [Hit(number / 8, 60 + number % 2, 64) for number in range(400)]
        np.testing.assert_allclose(describe_notes(played)[:, 1], 8 / 4, rtol=0.06)

    def play(self, louder_ms):
        """Play two recordings and predict them with known effects."""
        rng = np.random.default_rng(0)
        recordings = {}
        # The harder recording is louder, so comparing across recordings would mislead.
        for recording, base, loudness in (("easy", 0.7, 40), ("hard", 0.3, 80)):
            times = np.cumsum(rng.choice([0.12, 0.3, 0.5], 6000))
            keys = rng.integers(60, 63, len(times))
            velocities = rng.integers(loudness - 20, loudness + 21, len(times))
            played = [
                Hit(round(float(time), 6), int(key), int(velocity))
                for time, key, velocity in zip(times, keys, velocities)
            ]
            louder, _, repeats = describe_notes(played).T
            chance = base + 0.1 * (louder - loudness / 20) - 0.1 * repeats
            late = 0.001 * louder_ms * (louder - loudness / 20)
            predicted = [
                hit._replace(time_s=hit.time_s + float(delay))
                for hit, found, delay in zip(played, rng.random(len(played)) < chance, late)
                if found
            ]
            recordings[recording] = played, predicted
        return recordings

    def test_finds_known_effects_in_recordings_of_different_difficulty(self):
        run = self.play(louder_ms=3)
        effects = dict(zip(OUTCOMES, measure_effects(run)))
        for outcome, expected, error in (
            ("% found within 10 ms", (10, 0, -10), 4),
            ("ms late", (3, 0, 0), 1e-9),
        ):
            for (effect, low, high), true in zip(effects[outcome], expected, strict=True):
                with self.subTest(outcome, true=true):
                    self.assertLess(abs(effect - true), error)
                    self.assertTrue(low - 1e-9 < true < high + 1e-9)
                    self.assertLess(high - low, 4 * error)

        # The other run finds the same notes, but louder ones are only 1 ms later and not 3.
        difference = dict(zip(OUTCOMES, measure_effects(run, self.play(louder_ms=1))))
        np.testing.assert_allclose(difference["ms late"][:, 0], (2, 0, 0), atol=1e-9)
        np.testing.assert_allclose(difference["% found within 10 ms"], 0, atol=1e-9)

    def test_copies_of_the_same_notes_do_not_make_the_ranges_narrower(self):
        run = self.play(louder_ms=3)
        copies = {
            name: tuple(
                sorted(hit._replace(pad=hit.pad + n) for hit in side for n in (0, 9))
                for side in sides
            )
            for name, sides in run.items()
        }
        np.testing.assert_allclose(measure_effects(copies), measure_effects(run), atol=1e-6)

    def test_a_recording_without_matches_has_no_timing_errors(self):
        run = self.play(louder_ms=3)
        late = OUTCOMES.index("ms late")
        expected = measure_effects(run)[late, :, 0]
        found = measure_effects(run | {"missed": (run["easy"][0], [])})[late, :, 0]
        np.testing.assert_allclose(found, expected)
        with self.assertRaisesRegex(ValueError, "too few"):
            measure_effects({"missed": (run["easy"][0], [])})

    def test_leaves_out_repeats_that_come_too_soon(self):
        played, predicted = self.play(louder_ms=3)["easy"]
        early = [hit._replace(time_s=hit.time_s + 0.07) for hit in played[::9]]
        everything = sorted(played + early)
        missed = measure_effects({"easy": (everything, predicted)})
        found = measure_effects({"easy": (everything, sorted(predicted + early))})
        ten_ms = OUTCOMES.index("% found within 10 ms")
        np.testing.assert_allclose(missed[ten_ms], found[ten_ms])

    def test_counts_the_quick_repeats_found(self):
        # Three quick repeats. One is found 7 ms late, one 15 ms late and one not at all.
        played = [Hit(time, 60, 64) for time in (1, 1.125, 2, 2.125, 3, 3.125)]
        late = [0, 0.007, 0, 0.015, 0]
        predicted = [hit._replace(time_s=hit.time_s + s) for hit, s in zip(played, late)]
        # A slow note on its own, and a repeat that comes too soon to be a new press.
        other = [Hit(1, 60, 64), Hit(1.05, 60, 64), Hit(5, 60, 64)]
        found = quick_repeats_found({"a": (played, predicted), "b": (other, [])})
        np.testing.assert_allclose(found, [0, 100 / 3, 200 / 3, 200 / 3])

    def test_needs_quick_repeats(self):
        played = [Hit(number / 2, 60, 40 + number % 7) for number in range(200)]
        with self.assertRaisesRegex(ValueError, "too few soft, fast or quickly repeated"):
            measure_effects({"slow": (played, played[::2])})
