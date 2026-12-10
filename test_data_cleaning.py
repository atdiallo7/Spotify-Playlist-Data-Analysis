"""Tests for the shared cleaning rules in utils/data_cleaning.py.

Run from the repository root:
    python -m unittest test_data_cleaning -v

Each case uses a small inline DataFrame rather than the real CSVs, so the
suite runs in well under a second and fails for one clear reason.
"""

import unittest

import pandas as pd

from utils.data_cleaning import (
    TrackTableCleaner,
    dedupe_recordings,
    drop_failed_analyses,
    normalize_genre_labels,
)


class TestNormalizeGenreLabels(unittest.TestCase):

    def test_spaces_become_hyphens(self):
        # the bug this exists for: two sources spelling one genre two ways
        labels = pd.Series(["hip hop", "hip-hop", "hard rock"])
        self.assertEqual(
            list(normalize_genre_labels(labels)),
            ["hip-hop", "hip-hop", "hard-rock"],
        )

    def test_case_and_padding_are_stripped(self):
        labels = pd.Series(["  K-Pop ", "LATIN"])
        self.assertEqual(list(normalize_genre_labels(labels)),
                         ["k-pop", "latin"])

    def test_one_genre_no_longer_splits_in_two(self):
        labels = pd.Series(["hip hop", "hip-hop"])
        self.assertEqual(normalize_genre_labels(labels).nunique(), 1)


class TestDropFailedAnalyses(unittest.TestCase):

    def test_zero_tempo_rows_are_removed(self):
        frame = pd.DataFrame({"Tempo": [120.0, 0.0, 98.5]})
        self.assertEqual(list(drop_failed_analyses(frame)["Tempo"]),
                         [120.0, 98.5])

    def test_missing_marker_column_is_left_alone(self):
        frame = pd.DataFrame({"Energy": [0.0, 0.5]})
        self.assertEqual(len(drop_failed_analyses(frame)), 2)

    def test_genuine_zeros_in_other_columns_survive(self):
        # Instrumentalness 0.0 is the real value for anything with vocals
        frame = pd.DataFrame({"Tempo": [120.0], "Instrumentalness": [0.0]})
        self.assertEqual(len(drop_failed_analyses(frame)), 1)


class TestDedupeRecordings(unittest.TestCase):

    def setUp(self):
        self.frame = pd.DataFrame({
            "Track Name": ["Rockin'", "Rockin'", "Other"],
            "Artist Name(s)": ["Brenda Lee", "Brenda Lee", "Brenda Lee"],
            "Tempo": [140.5, 71.1, 100.0],
        })

    def test_same_title_and_artist_collapses_to_one_row(self):
        self.assertEqual(len(dedupe_recordings(self.frame)), 2)

    def test_differing_features_do_not_prevent_the_match(self):
        # 140.5 vs 71.1 BPM is a beat-tracking octave error, one recording
        kept = dedupe_recordings(self.frame)
        self.assertEqual(list(kept["Tempo"]), [140.5, 100.0])

    def test_within_keeps_one_row_per_genre(self):
        frame = self.frame.assign(Genre=["jazz", "blues", "jazz"])
        self.assertEqual(len(dedupe_recordings(frame, within=["Genre"])), 3)

    def test_custom_artist_column(self):
        frame = self.frame.rename(
            columns={"Artist Name(s)": "Artist Name(s) Text"}
        )
        kept = dedupe_recordings(frame, artist="Artist Name(s) Text")
        self.assertEqual(len(kept), 2)

    def test_missing_column_raises(self):
        with self.assertRaises(KeyError):
            dedupe_recordings(pd.DataFrame({"Track Name": ["a"]}))


class TestTrackTableCleaner(unittest.TestCase):

    def setUp(self):
        self.frame = pd.DataFrame({
            "Track Name": ["a", "a", "b", "c"],
            "Artist Name(s)": ["x", "x", "y", "z"],
            "Genre": ["hip hop", "hip hop", "hip-hop", "jazz"],
            "Tempo": [120.0, 120.0, 98.0, 0.0],
        })

    def test_applies_every_rule(self):
        cleaner = TrackTableCleaner(genre="Genre")
        cleaned = cleaner.clean(self.frame)
        # one duplicate of "a" dropped, and "c" dropped for tempo 0
        self.assertEqual(len(cleaned), 2)
        self.assertEqual(sorted(cleaned["Genre"].unique()), ["hip-hop"])

    def test_counts_are_recorded_separately(self):
        cleaner = TrackTableCleaner(genre="Genre")
        cleaner.clean(self.frame)
        self.assertEqual(cleaner.duplicates_removed, 1)
        self.assertEqual(cleaner.failures_removed, 1)

    def test_input_frame_is_not_modified(self):
        before = self.frame.copy()
        TrackTableCleaner(genre="Genre").clean(self.frame)
        pd.testing.assert_frame_equal(self.frame, before)

    def test_genre_is_optional(self):
        frame = self.frame.drop(columns="Genre")
        self.assertEqual(len(TrackTableCleaner().clean(frame)), 2)

    def test_within_genre_configuration(self):
        cleaner = TrackTableCleaner(within=["Genre"], genre="Genre")
        cleaned = cleaner.clean(self.frame)
        # "a" by "x" is twice under one genre, so one copy goes
        self.assertEqual(cleaner.duplicates_removed, 1)
        self.assertEqual(len(cleaned), 2)


if __name__ == "__main__":
    unittest.main()
