"""
Genre similarities and differences from Spotify audio features.

Everything here takes a "long" DataFrame with one row per track-genre pair
(columns: Track URI, Track Name, Genre, plus the audio features) and returns
either a tidy DataFrame or a Plotly figure, so the same calls work in the
notebook and in the Streamlit app.
"""

import numpy as np
import pandas as pd
import plotly.express as px

# Audio features only; popularity says nothing about how a song sounds
AUDIO_FEATURES = [
    "Danceability",
    "Energy",
    "Valence",
    "Acousticness",
    "Instrumentalness",
    "Speechiness",
    "Liveness",
    "Tempo",
    "Loudness",
]

# Shared palette. Grey carries the context, one colour carries the point.
# ACCENT appears only where a second group is itself part of the finding.
#
# The greys are mid-tone on purpose. Streamlit ships a light and a dark theme
# and these charts draw on a transparent background in both, so anything near
# pure black or pure white would vanish in one of them.
TEMPLATE = "plotly_white"
DIVERGING = "RdBu_r"

HIGHLIGHT = "#1DB954"   # Spotify green, for whatever is being pointed at
ACCENT = "#C2365B"      # muted red, for a contrasting group that matters
GREY_MARK = "#9CA3AF"   # context data, deliberately recessive
GREY_RULE = "#D1D5DB"   # reference lines
GREY_LABEL = "#8A8F98"  # direct labels sitting on grey data
GREY_TEXT = "#808495"   # axis text and subtitles
GREY_TITLE = "#808495"  # headline; Streamlit's own text colour takes over

# Streamlit's type stack, so a chart does not announce itself as a foreign
# object dropped into the page.
FONT = ("Source Sans 3, Source Sans Pro, -apple-system, BlinkMacSystemFont, "
        "Segoe UI, Roboto, sans-serif")

# Passed to st.plotly_chart. Nobody reading a bar chart needs a lasso tool.
PLOTLY_CONFIG = {"displayModeBar": False, "scrollZoom": False}


# Minimum track-genre rows before a genre's average profile is trustworthy.
# A mean over 20 tracks carries a standard error near 1/sqrt(20) = 0.22 SD,
# which is larger than several of the genre differences this app reports, so
# everything uses the same 100-row floor the ML functions already used.
MIN_TRACKS = 100

# Spotify returns 0.0 across several fields at once when its audio analyser
# fails on a track (white noise, spoken word, very quiet ambient). A tempo of
# exactly 0 BPM is the reliable marker: on every such row Danceability,
# Valence and Speechiness are 0.0 too, while Loudness and Acousticness still
# hold real values. Those zeros mean "no measurement", not "slow and sad".
SENTINEL_MARKER = "Tempo"


def clean_genre_tracks(genre_tracks, features=AUDIO_FEATURES, verbose=False):
    """Fix the data problems in the raw track-genre table.

    Call this once, right after reading the CSV, before anything else here.

    Genre labels arrive from two sources with different slug conventions: the
    public dataset uses hyphens ("hip-hop") and the personal exports use
    spaces ("hip hop"). Left alone, `hip-hop` (991 rows) and `hip hop` (51
    rows) survive as two disjoint genres with no tracks in common, as do
    `hard-rock` (998) and `hard rock` (107). They then show up as separate
    points on the genre map, separate dropdown entries, and separate classes
    that the classifier reports being "confused" between -- a measurement
    artifact rather than anything musical.

    The same recording is also re-released across compilations under
    different Track URIs. 4,768 name+artist pairs map to several URIs, and
    2,365 of those have byte-identical feature vectors across all nine
    features, so they are provably one recording rather than a remaster.
    They are badly uneven across genres -- 52% of `jazz` rows, 49% of
    `dance`, 44% of `rock` -- so they both reweight those genres' profiles
    and blur the separation between genres.

    Finally, 159 rows are analyser failures: Tempo, Danceability, Valence and
    Speechiness all sit at exactly 0.0 on precisely the same rows. They are
    concentrated in quiet genres (13.8% of `sleep`, 4.3% of `hymns`) and drag
    those genres' profiles toward "slow, undanceable and sad" for a reason
    that has nothing to do with how they sound.

    These rows are dropped rather than set to NaN: NearestNeighbors,
    silhouette_samples and LogisticRegression all reject NaN, which would
    break three of the deep-dive tabs, and this is 0.14% of the table.
    """
    out = genre_tracks.copy()
    before = len(out)

    # one spelling per genre, so the two sources line up
    out["Genre"] = (
        out["Genre"].astype(str).str.strip().str.lower().str.replace(" ", "-")
    )

    # same recording under a different URI: identical name, artist and every
    # audio feature. Keyed per genre so a track legitimately tagged with two
    # genres keeps one row under each.
    key = ["Track Name", "Artist Name(s) Text", "Genre"] + list(features)
    out = out.drop_duplicates(subset=key)
    deduped = before - len(out)

    # analyser-failure rows, dropped whole
    failed = int((out[SENTINEL_MARKER] == 0).sum())
    out = out[out[SENTINEL_MARKER] != 0]

    # merging labels can make a track-genre pair appear twice
    out = out.drop_duplicates(subset=["Track URI", "Genre"])
    out = out.reset_index(drop=True)

    if verbose:
        genres_before = genre_tracks["Genre"].nunique()
        print(f"{before} rows -> {len(out)}; "
              f"{genres_before} genres -> {out['Genre'].nunique()}; "
              f"{deduped} duplicate recordings, {failed} failed analyses")
    return out


def standardize(genre_tracks, features=AUDIO_FEATURES):
    """Z-score each feature across all tracks.

    Tempo and loudness are on very different scales than the 0-1 features,
    so without this they would dominate every distance.
    """
    out = genre_tracks.copy()
    values = out[features]
    out[features] = (values - values.mean()) / values.std()
    return out


def genre_profiles(genre_tracks, features=AUDIO_FEATURES, min_tracks=MIN_TRACKS):
    """Average standardized feature value per genre (one row per genre).

    A value of +1 means the genre sits one standard deviation above the
    average song on that feature.
    """
    z = standardize(genre_tracks, features)
    sizes = z["Genre"].value_counts()
    keep = sizes[sizes >= min_tracks].index
    profiles = z[z["Genre"].isin(keep)].groupby("Genre")[features].mean()
    profiles["Tracks"] = sizes[profiles.index]
    return profiles


def feature_importance(genre_tracks, features=AUDIO_FEATURES):
    """How much of each feature's variation is explained by genre (eta squared).

    0 means genre tells you nothing about the feature; 1 means songs inside a
    genre are identical on it. This is the one-way ANOVA effect size.
    """
    rows = []
    for feature in features:
        values = genre_tracks[[feature, "Genre"]].dropna()
        grand_mean = values[feature].mean()
        total = ((values[feature] - grand_mean) ** 2).sum()
        groups = values.groupby("Genre")[feature].agg(["mean", "size"])
        between = (groups["size"] * (groups["mean"] - grand_mean) ** 2).sum()
        rows.append({"Feature": feature, "Explained by Genre": between / total})
    return (
        pd.DataFrame(rows)
        .sort_values("Explained by Genre", ascending=False)
        .reset_index(drop=True)
    )


def genre_distances(profiles, features=AUDIO_FEATURES):
    """Euclidean distance between every pair of genre profiles (square matrix)."""
    points = profiles[features].to_numpy()
    diff = points[:, None, :] - points[None, :, :]
    dist = np.sqrt((diff ** 2).sum(axis=2))
    return pd.DataFrame(dist, index=profiles.index, columns=profiles.index)


def genre_pairs_ranked(distances):
    """Every unique genre pair with its distance, closest first."""
    upper = np.triu(np.ones(distances.shape, dtype=bool), k=1)
    pairs = (
        distances.where(upper)
        .rename_axis(index="Genre A", columns="Genre B")
        .stack()
        .dropna()
        .rename("Distance")
        .reset_index()
    )
    return pairs.sort_values("Distance").reset_index(drop=True)


def nearest_genres(distances, genre, n=5):
    """The n genres that sound most like `genre`, closest first."""
    row = distances[genre].drop(genre).sort_values()
    return row.head(n).rename("Distance").reset_index().rename(
        columns={"index": "Genre"}
    )


def genre_spread(genre_tracks, features=AUDIO_FEATURES, min_tracks=MIN_TRACKS):
    """Average within-genre standard deviation of the standardized features.

    Low spread means the label describes a consistent sound; high spread
    means the genre is a grab bag.
    """
    z = standardize(genre_tracks, features)
    sizes = z["Genre"].value_counts()
    keep = sizes[sizes >= min_tracks].index
    spread = z[z["Genre"].isin(keep)].groupby("Genre")[features].std()
    return (
        spread.mean(axis=1)
        .rename("Spread")
        .sort_values()
        .reset_index()
    )


# ---------------------------------------------------------------- charts
#
# These charts follow Cole Nussbaumer Knaflic's Storytelling with Data. Five
# habits do most of the work.
#
# Put the finding in the title. "Which features differ most between genres?"
# makes the reader do the analysis again. Naming the answer does not.
#
# Spend colour carefully. Everything starts grey and only the thing being
# argued turns green, which means a reader's eye lands on the point before
# they have consciously read anything.
#
# Cut whatever is not carrying information: gridlines, borders, and an x-axis
# that repeats numbers already printed on the bars.
#
# Label series on the data itself. A legend makes the eye travel to a key and
# back for every comparison.
#
# Sort by the value shown, so position means something.


def _declutter(fig, height=400):
    """Strip the Plotly chrome and hand the chart over to Streamlit's theme.

    Both backgrounds are transparent, so the figure picks up whatever page it
    lands on. Axis labels get `automargin`, which lets Plotly reserve exactly
    the room the longest genre name needs rather than a guess that clips on a
    narrow window and leaves a gutter on a wide one.
    """
    fig.update_layout(
        height=height,
        template=TEMPLATE,
        showlegend=False,
        font=dict(family=FONT, size=14, color=GREY_TEXT),
        title=dict(font=dict(family=FONT, size=16, color=GREY_TITLE),
                   x=0, xanchor="left", y=0.98, yanchor="top"),
        margin=dict(l=10, r=30, t=86, b=40),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        hoverlabel=dict(font=dict(family=FONT, size=13)),
    )
    fig.update_xaxes(showgrid=False, zeroline=False, showline=False, ticks="",
                     automargin=True)
    fig.update_yaxes(showgrid=False, zeroline=False, showline=False, ticks="",
                     automargin=True)
    return fig


def _takeaway(title, detail):
    """Takeaway headline with the supporting detail as a smaller subtitle."""
    return (f"<span style='font-size:16px'>{title}</span><br>"
            f"<span style='font-size:13px;color:{GREY_TEXT}'>{detail}</span>")


def _label(fig, text, x, y, color, **kwargs):
    """Direct label on the data, used instead of a legend."""
    fig.add_annotation(
        x=x, y=y, text=f"<b>{text}</b>", showarrow=False,
        font=dict(size=13, color=color), **kwargs
    )
    return fig


def plot_feature_importance(importance):
    """Horizontal bar: which features differ most between genres.

    The weak features stay grey so the eye lands on the ones that actually
    define a genre's sound.
    """
    plot_df = importance.sort_values("Explained by Genre", ascending=False).copy()
    # Below this share a feature tells you almost nothing about genre.
    strong = plot_df["Explained by Genre"] >= 0.30
    plot_df["Colour"] = np.where(strong, HIGHLIGHT, GREY_MARK)

    fig = px.bar(
        plot_df,
        x="Explained by Genre",
        y="Feature",
        orientation="h",
        text_auto=".0%",
        title=_takeaway(
            "Whether a song is acoustic says the most about its genre",
            "Tempo and liveness come last. Metal and classical can sit at the "
            "same BPM, so speed alone tells you very little.",
        ),
    )
    fig.update_traces(
        marker_color=plot_df["Colour"],
        textposition="outside",
        textfont=dict(size=12, color=GREY_TEXT),
        cliponaxis=False,
        hovertemplate="%{y}: %{x:.0%} of variation<extra></extra>",
    )
    fig.update_yaxes(autorange="reversed", title=None,
                     tickfont=dict(size=13, color=GREY_TEXT))
    # Every bar is labelled, so the axis itself is redundant ink.
    fig.update_xaxes(visible=False, range=[0, plot_df["Explained by Genre"].max() * 1.18])
    return _declutter(fig, height=420)


def plot_profile_heatmap(profiles, genres, features=AUDIO_FEATURES):
    """Heatmap of standardized feature means for the chosen genres.

    Red = above the average song, blue = below. Genres are ordered by energy
    so the quiet camp and the loud camp separate into blocks, and the cell
    values are printed so the colourbar is not needed.
    """
    subset = profiles.loc[genres, features].sort_values("Energy")
    fig = px.imshow(
        subset,
        color_continuous_scale=DIVERGING,
        color_continuous_midpoint=0,
        zmin=-2,
        zmax=2,
        aspect="auto",
        text_auto=".1f",
        title=_takeaway(
            "Two camps: quiet and acoustic, or loud and produced",
            "Read a cell as standard deviations from the average song on "
            "Spotify. Red is more, blue is less.",
        ),
    )
    fig.update_traces(
        textfont=dict(size=11),
        hovertemplate="%{y} - %{x}: %{z:.2f} SD<extra></extra>",
    )
    fig.update_xaxes(side="top", title=None, tickfont=dict(size=12, color=GREY_TEXT))
    fig.update_yaxes(title=None, tickfont=dict(size=12, color=GREY_TEXT))
    fig = _declutter(fig, height=max(360, 34 * len(subset) + 150))
    # Printed values make the colourbar redundant.
    fig.update_layout(coloraxis_showscale=False, margin=dict(t=110))
    return fig


def plot_genre_map(profiles, features=AUDIO_FEATURES, highlight=None):
    """2-D map of genres via PCA on their profiles; close points sound alike.

    Unselected genres are grey context; the selected ones are labelled
    directly on the point. Uses an SVD so no extra dependency is needed.
    """
    points = profiles[features].to_numpy()
    centered = points - points.mean(axis=0)
    _, s, vt = np.linalg.svd(centered, full_matrices=False)
    coords = centered @ vt[:2].T
    explained = (s ** 2 / (s ** 2).sum())[:2]

    # name each axis after the features that drive it most
    def axis_label(component, share):
        loadings = pd.Series(component, index=features)
        top = loadings.abs().sort_values(ascending=False).index[:2]
        parts = [f"{'+' if loadings[f] > 0 else '-'}{f}" for f in top]
        return f"{' / '.join(parts)}  ({share:.0%} of the variation)"

    plot_df = pd.DataFrame(
        {"PC1": coords[:, 0], "PC2": coords[:, 1], "Genre": profiles.index,
         "Tracks": profiles["Tracks"].to_numpy()}
    )
    selected = plot_df["Genre"].isin(highlight) if highlight else pd.Series(
        True, index=plot_df.index
    )

    fig = px.scatter(
        plot_df,
        x="PC1",
        y="PC2",
        text=plot_df["Genre"].where(selected, ""),
        hover_name="Genre",
        hover_data={"Tracks": True, "PC1": False, "PC2": False},
        title=_takeaway(
            "The quiet genres get their own corner. Everything else piles up",
            "Nine features squeezed down to two axes. Short distance means "
            "similar sound, and that crowd on the right is the problem.",
        ),
    )
    fig.update_traces(
        marker=dict(
            size=np.where(selected, 11, 7),
            color=np.where(selected, HIGHLIGHT, GREY_MARK),
            line=dict(width=0),
            opacity=1,
        ),
        textposition="top center",
        textfont=dict(size=11, color=GREY_TITLE),
        cliponaxis=False,
    )
    fig = _declutter(fig, height=620)
    fig.update_layout(
        xaxis_title=axis_label(vt[0], explained[0]),
        yaxis_title=axis_label(vt[1], explained[1]),
    )
    # Only the relative positions mean anything, so drop the tick numbers.
    fig.update_xaxes(showticklabels=False)
    fig.update_yaxes(showticklabels=False)
    return fig


def plot_genre_compare(profiles, genre_a, genre_b, features=AUDIO_FEATURES):
    """Side-by-side bars for two genres, sorted by how much they differ.

    Genre A is green, genre B is grey, and both are labelled on their own top
    bar instead of in a legend.
    """
    pair = profiles.loc[[genre_a, genre_b], features].T
    order = (pair[genre_a] - pair[genre_b]).abs().sort_values(ascending=False).index
    long = (
        pair.loc[order]
        .rename_axis("Feature")
        .reset_index()
        .melt(id_vars="Feature", var_name="Genre", value_name="z")
    )
    fig = px.bar(
        long,
        x="z",
        y="Feature",
        color="Genre",
        barmode="group",
        orientation="h",
        text_auto=".1f",
        color_discrete_map={genre_a: HIGHLIGHT, genre_b: GREY_MARK},
        title=_takeaway(
            f"{order[0]} is what really separates {genre_a} from {genre_b}",
            "Widest gap first. Zero is the average song, so a bar to the left "
            "means below average.",
        ),
    )
    fig.update_traces(
        textposition="outside",
        textfont=dict(size=11, color=GREY_TEXT),
        cliponaxis=False,
        hovertemplate="%{fullData.name} - %{y}: %{x:.2f} SD<extra></extra>",
    )
    fig.update_yaxes(autorange="reversed", title=None,
                     tickfont=dict(size=13, color=GREY_TEXT))
    fig.update_xaxes(title=None, visible=False)
    fig = _declutter(fig, height=460)
    # Direct labels on the top pair of bars, in place of a legend.
    top = order[0]
    _label(fig, genre_a, x=pair.loc[top, genre_a], y=top, color=HIGHLIGHT,
           yshift=22, xanchor="center")
    _label(fig, genre_b, x=pair.loc[top, genre_b], y=top, color=GREY_LABEL,
           yshift=-22, xanchor="center")
    # A reference line at the average song, drawn faintly behind the bars.
    fig.add_vline(x=0, line_width=1, line_color=GREY_RULE, layer="below")
    return fig


def plot_spread(spread, n=10):
    """Most consistent and most varied genres, side by side.

    The varied genres are the finding, so they carry the colour and the
    consistent ones stay grey as the comparison.
    """
    consistent = spread.head(n).assign(Type="Most consistent")
    varied = spread.tail(n).assign(Type="Most varied")
    both = pd.concat([consistent, varied])
    both["Colour"] = np.where(both["Type"] == "Most varied", ACCENT, GREY_MARK)
    both = both.sort_values("Spread")

    fig = px.bar(
        both,
        x="Spread",
        y="Genre",
        orientation="h",
        text_auto=".2f",
        custom_data=["Type"],
        title=_takeaway(
            "Some labels describe a sound. Others just describe a shelf",
            "A low bar means the genre's songs sit close together. The worst "
            "offenders are labels built around a country or an occasion.",
        ),
    )
    fig.update_traces(
        marker_color=both["Colour"],
        textposition="outside",
        textfont=dict(size=11, color=GREY_TEXT),
        cliponaxis=False,
        hovertemplate="%{y}: %{x:.2f} average spread<br>%{customdata[0]}<extra></extra>",
    )
    fig.update_yaxes(categoryorder="array", categoryarray=both["Genre"].tolist(),
                     title=None, tickfont=dict(size=12, color=GREY_TEXT))
    fig.update_xaxes(visible=False, range=[0, both["Spread"].max() * 1.12])
    fig = _declutter(fig, height=600)
    _label(fig, "Most varied", x=both["Spread"].max(), y=both["Genre"].iloc[-1],
           color=ACCENT, yshift=20, xanchor="right")
    _label(fig, "Most consistent", x=both["Spread"].min(), y=both["Genre"].iloc[0],
           color=GREY_LABEL, yshift=-20, xanchor="left")
    return fig
