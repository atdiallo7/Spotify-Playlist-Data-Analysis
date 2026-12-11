"""Cleaning rules shared by every dataset the app loads.

The project reads two unrelated tables -- the recommender's
``songs_with_clusters.csv`` and the genre analysis's ``genre_tracks.csv.gz``
-- and they disagree about column names: the recommender calls the artist
column ``Artist Name(s)`` while the genre table calls it
``Artist Name(s) Text``. So each function here takes the column names it
needs instead of assuming them, and every loader applies the same rules at
the point it reads its file.

Before this module the duplicate rule lived in four places with three
different spellings: once per recommender function at the end of its
pipeline (recommend_mood_activity, recommend_hybrid, build_playlist) and
once in the genre cleaner. Fixing one never fixed the others.
"""

import pandas as pd


def normalize_genre_labels(genres):
    """Lowercase, trim and hyphenate a Series of genre labels.

    The two data sources use different slug conventions -- the public
    dataset hyphenates ("hip-hop"), the personal exports use spaces
    ("hip hop") -- so without this the same genre survives as two labels
    with no tracks in common.
    """
    return genres.astype(str).str.strip().str.lower().str.replace(" ", "-")


def drop_failed_analyses(frame, marker="Tempo"):
    """Drop rows where Spotify's audio analyser returned its all-zero record.

    A tempo of exactly 0 BPM is the reliable marker. On every such row
    Danceability, Valence and Speechiness are 0.0 as well, while Loudness
    and Acousticness still hold real values, so the zeros mean "no
    measurement" rather than "slow and sad".

    Rows are dropped whole rather than set to NaN: NearestNeighbors,
    silhouette_samples and LogisticRegression all reject NaN.
    """
    if marker not in frame.columns:
        return frame
    return frame[frame[marker] != 0]


def dedupe_recordings(frame, name="Track Name", artist="Artist Name(s)",
                      within=()):
    """Keep one row per recording, matching on title and artist.

    The same recording is re-released across compilations under different
    Track URIs, so deduplicating on Track URI alone does not catch it.
    "Rockin' Around The Christmas Tree" by Brenda Lee appears 45 times in
    the genre table under 45 URIs.

    Matching on title and artist alone is deliberate. Many copies have
    slightly different audio analysis -- the same Brenda Lee track is
    measured at both 140.5 and 71.1 BPM, exactly half, a beat-tracking
    octave error -- so requiring identical features would miss them. The
    trade-off is that a genuinely different recording sharing a title with
    its own artist is collapsed too; re-recordings and live versions
    normally carry a distinguishing suffix in the title, so this is rare.

    `within` names extra columns that must also match, so a track tagged
    with several genres keeps one row under each.

    Keeps the first occurrence, which is stable for a given input file.
    """
    columns = [name, artist, *within]
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise KeyError(f"cannot deduplicate, missing columns: {missing}")
    return frame.drop_duplicates(subset=columns)


class TrackTableCleaner:
    """Applies the cleaning rules to one track table and counts what it cut.

    The two tables need the same rules with different column names, so the
    names live on the instance and both loaders configure one of these
    instead of repeating the names at every call. Keeping the counts as
    attributes is the reason this is a class rather than a function: the
    caller wants the breakdown afterwards, not just the cleaned frame.
    """

    def __init__(self, artist="Artist Name(s)", within=(), genre=None):
        self.artist = artist
        self.within = tuple(within)
        self.genre = genre
        self.duplicates_removed = 0
        self.failures_removed = 0

    def clean(self, frame):
        """Return the cleaned frame, recording how much each rule removed."""
        out = frame.copy()

        if self.genre is not None:
            out[self.genre] = normalize_genre_labels(out[self.genre])

        before = len(out)
        out = dedupe_recordings(out, artist=self.artist, within=self.within)
        self.duplicates_removed = before - len(out)

        before = len(out)
        out = drop_failed_analyses(out)
        self.failures_removed = before - len(out)

        return out
