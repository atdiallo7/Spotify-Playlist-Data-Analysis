"""Four-tab Streamlit interface for the team's Spotify recommendation project.

Keep this beside playlist_recommender.py in the repository root.
Run: python -m streamlit run playlist_demo.py
"""

import re

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
import altair as alt

from pathlib import Path

from utils.genre_analysis import (
    clean_genre_tracks,
    PLOTLY_CONFIG,
    feature_importance,
    genre_distances,
    genre_pairs_ranked,
    genre_profiles,
    genre_spread,
    nearest_genres,
    plot_feature_importance,
    plot_genre_compare,
    plot_genre_map,
    plot_profile_heatmap,
    plot_spread,
)
from recommendation import  (
    FEATURES,
    MOOD_PROFILES,
    build_playlist,
    genre_column,
    load_songs,
    recommend_hybrid,
    recommend_mood_activity,
)


st.set_page_config(page_title="Spotify Smart Playlist", page_icon="🎵", layout="wide")
st.title("🎵 Spotify Smart Playlist")
st.caption("Personalized recommendations using the team's seven prepared audio features")


@st.cache_data(show_spinner="Loading Spotify songs...")
def get_songs():
    # Load the team's processed dataset.
    return load_songs()


# Track-genre table for the Trends tab, written by the last cell of
# FINAL.ipynb. Separate from the recommender's dataset on purpose.
GENRE_DATA_PATH = (
    Path(__file__).resolve().parent / "data" / "processed" / "genre_tracks.csv.gz"
)

# A readable spread of familiar genres to open the Trends tab on.
DEFAULT_TREND_GENRES = [
    "classical", "ambient", "jazz", "country", "pop", "r-n-b",
    "k-pop", "hip-hop", "rock", "latin", "edm", "metal",
]


@st.cache_data(show_spinner="Measuring genre trends...")
def get_genre_trends():
    # Everything here is independent of user input, so it runs once per
    # session and every widget below reads the cached result.
    genre_tracks = clean_genre_tracks(pd.read_csv(GENRE_DATA_PATH))
    profiles = genre_profiles(genre_tracks)
    return (
        profiles,
        genre_distances(profiles),
        feature_importance(genre_tracks),
        genre_spread(genre_tracks),
    )


try:
    songs = get_songs()
except (FileNotFoundError, ValueError) as error:
    st.error(str(error))
    st.stop()

if songs.empty:
    st.error("No usable songs were found in the dataset.")
    st.stop()

if "favorite_uris" not in st.session_state:
    st.session_state["favorite_uris"] = []


# Display a result table, CSV download, and Spotify player.
def show_playlist(results, prefix, filename):
    if results is None or results.empty:
        st.warning("No songs found. Try a different selection.")
        return

    st.success(f"Found {len(results)} songs!")
        # Show user-friendly playlist information.
    display_columns = ["Track Name", "Artist Name(s)", "Genre"]

    display_columns = [
        col for col in display_columns if col in results.columns
    ]

    st.dataframe(
        results[display_columns],
        hide_index=True,
        use_container_width=True
    )

    # Display technical information separately.
    with st.expander("Technical Details"):
        st.dataframe(results, hide_index=True)
        
    st.download_button(
        "Download playlist as CSV",
        data=results.to_csv(index=False).encode("utf-8"),
        file_name=filename,
        mime="text/csv",
        key=f"{prefix}_download",
    )

    with st.expander("🎧 Listen to a recommended song", expanded=False):
        selected_index = st.selectbox(
            "Choose a song",
            options=range(len(results)),
            format_func=lambda i: (
                f"{results.iloc[i]['Track Name']} — "
                f"{results.iloc[i]['Artist Name(s)']}"
            ),
            key=f"{prefix}_listen",
        )
        selected = results.iloc[selected_index]

        # Prefer exact track IDs when included in the results.
        if "Track URI" in results.columns:
            track_uri = selected["Track URI"]
        else:
            matching = songs[
                (songs["Track Name"] == selected["Track Name"])
                & (songs["Artist Name(s)"] == selected["Artist Name(s)"])
            ]
            track_uri = matching.iloc[0]["Track URI"] if not matching.empty else ""

        uri = str(track_uri).strip()
        matched = re.search(
            r"(?:spotify:track:|open\.spotify\.com/track/)([A-Za-z0-9]{22})",
            uri,
        )
        if matched:
            track_id = matched.group(1)
        elif re.fullmatch(r"[A-Za-z0-9]{22}", uri):
            track_id = uri
        else:
        
            track_id = None

        if track_id:
            components.iframe(
                f"https://open.spotify.com/embed/track/{track_id}",
                height=160,
            )
            st.link_button(
                "Open in Spotify",
                f"https://open.spotify.com/track/{track_id}",
            )
        else:
            st.info("Spotify playback is unavailable for this track.")


# Evaluate the variety and duplicates in recommended playlists.
def evaluate_playlist(results):
    keys = ["Track Name", "Artist Name(s)"]
    unique = results.drop_duplicates(subset=keys)
    duplicates = len(results) - len(unique)
    artist_variety = (
        100 * results["Artist Name(s)"].nunique() / len(results)
    )

    # Find the audio features for recommended songs.
    matched = unique[keys].merge(
        songs[keys + FEATURES].drop_duplicates(subset=keys),
        on=keys,
        how="inner",
    )
    features = matched[FEATURES].apply(
        pd.to_numeric, errors="coerce"
    ).dropna()

    diversity = (
        float(features.std(ddof=0).mean())
        if len(features) > 1 else 0.0
    )

    return {
        "Songs": len(results),
        "Duplicates": duplicates,
        "Artist variety (%)": round(artist_variety, 1),
        "Audio diversity": round(diversity, 3),
    }


# Organize the app into five tabs.
tab_similar, tab_mood, tab_hybrid, tab_evaluation, tab_trends = st.tabs(
    ["🎵 Similar Songs", "🌿 Mood & Activity",
     "🎚️ Hybrid", "📊 Evaluation",
     "📈 Genre Trends"]
)


# TAB 1: SIMILAR SONGS
with tab_similar:
    st.subheader("1. Choose up to three favorite songs")

    query = st.text_input(
        "Search by song or artist",
        placeholder="Try Starboy",
        key="playlist_search"
    )

    if len(query.strip()) >= 2:
        matching = songs[
            songs["Track Name"].str.contains(
                query.strip(), case=False,
                regex=False, na=False
            )
            | songs["Artist Name(s)"].str.contains(
                query.strip(), case=False,
                regex=False, na=False
            )
        ].head(50)

        if matching.empty:
            st.info("No matching songs found.")
        else:
            choices = matching["Track URI"].tolist()

            labels = {
                row["Track URI"]: (
                    f'{row["Track Name"]} — '
                    f'{row["Artist Name(s)"]} '
                    f'[{str(row["Track URI"])[-6:]}]'
                )
                for _, row in matching.iterrows()
            }

            chosen = st.selectbox(
                "Matching songs",
                choices,
                format_func=lambda uri: labels[uri],
                key="matching_song"
            )

            if st.button(
                "Add favorite song",
                key="add_favorite"
            ):
                if chosen in st.session_state.favorite_uris:
                    st.info("You already added this song.")

                elif len(st.session_state.favorite_uris) >= 3:
                    st.warning(
                        "You can choose up to three favorite songs."
                    )

                else:
                    st.session_state.favorite_uris.append(chosen)
                    st.session_state.pop("similar_results", None)
                    st.session_state.pop("hybrid_results", None)
                    st.rerun()

    else:
        st.caption(
            "Type at least two characters to search the dataset."
        )

    # Display the selected favorite songs.
    if st.session_state.favorite_uris:
        st.write("**Chosen songs:**")

        chosen_rows = songs.set_index("Track URI")

        for index, uri in enumerate(
            st.session_state.favorite_uris
        ):
            if uri in chosen_rows.index:
                record = chosen_rows.loc[uri]
                left, right = st.columns([5, 1])

                left.write(
                    f'{index + 1}. {record["Track Name"]} — '
                    f'{record["Artist Name(s)"]}'
                )

                if right.button(
                    "Remove",
                    key=f"remove_favorite_{index}"
                ):
                    st.session_state.favorite_uris.pop(index)
                    st.session_state.pop("similar_results", None)
                    st.session_state.pop("hybrid_results", None)
                    st.rerun()

    # Choose the number of recommendations.
    st.subheader("2. Customize recommendations")

    count = st.select_slider(
        "Number of songs",
        options=[5, 10, 15],
        value=10,
        key="similar_count"
    )

    # Optional genre filtering.
    genre_available = genre_column(songs) is not None

       # Let users choose their genre preference.
    genre_mode = st.radio(
        "Genre preference",
        ["Audio similarity only", "Same genre", "Similar genre family"],
        disabled=not genre_available,
        key="genre_mode"
    )

    same_genre = genre_mode == "Same genre"
    same_family = genre_mode == "Similar genre family"

    if not genre_available:
        st.caption(
            "Genre filtering requires song-level genre labels. "
            "The genre heatmap alone does not provide these."
        )

    # Optional audio preferences.
    customize = st.checkbox(
        "Customize energy, danceability, and mood",
        key="customize"
    )

    energy = danceability = valence = None

    if customize:
        energy = st.slider(
            "Energy", 0.0, 1.0, 0.5, 0.05,
            key="similar_energy"
        )

        danceability = st.slider(
            "Danceability", 0.0, 1.0, 0.5, 0.05,
            key="similar_dance"
        )

        valence = st.slider(
            "Mood / valence", 0.0, 1.0, 0.5, 0.05,
            key="similar_valence"
        )

        st.caption(
            "These sliders adjust the combined audio profile. "
            "All seven features are used for similarity."
        )

    
   
    # Generate similar song recommendations.
    if st.button(
        "Build My Playlist",
        type="primary",
        key="build_similar"
    ):
        if not st.session_state.favorite_uris:
            st.warning("Please select a favorite song.")
        else:
            try:
                with st.spinner("Finding similar songs..."):
                    results = build_playlist(
                        songs,
                        st.session_state.favorite_uris,
                        count=count,
                        same_genre=same_genre,
                        same_family=same_family,
                        energy=energy,
                        danceability=danceability,
                        valence=valence
                    )

                st.session_state["similar_results"] = results
                st.success(f"Generated {len(results)} recommendations!")

            except Exception as error:
                st.exception(error)

    # Display recommendations below the button.
    similar_results = st.session_state.get("similar_results")

    if similar_results is not None:
        st.subheader("Your Similar Songs Playlist")

        show_playlist(
            similar_results,
            "similar",
            "similar_playlist.csv"
        )



# TAB 2: MOOD AND ACTIVITY
with tab_mood:
    st.subheader("Mood & Activity Recommendations")

    st.write(
        "Find music for studying, working out, "
        "relaxing, and other activities."
    )

    mood = st.selectbox(
        "Choose your mood or activity",
        list(MOOD_PROFILES),
        key="mood"
    )

    mood_count = st.select_slider(
        "How many songs?",
        options=[5, 10, 15],
        value=10,
        key="mood_count"
    )

    st.caption(
        "This method uses rule-based audio feature scores."
    )

    if st.button(
        "Generate Mood Playlist",
        key="generate_mood"
    ):
        st.session_state["mood_results"] = (
            recommend_mood_activity(
                songs, mood, mood_count
            )
        )

        st.session_state["mood_label"] = mood

    mood_results = st.session_state.get(
        "mood_results"
    )

    if mood_results is not None:
        st.subheader(
            f"{st.session_state.get('mood_label', 'Mood')} Playlist"
        )

        show_playlist(
            mood_results,
            "mood",
            "mood_playlist.csv"
        )


# TAB 3: HYBRID RECOMMENDATIONS
with tab_hybrid:
    st.subheader("Hybrid Music Recommendations")

    st.write(
        "Combine your favorite songs with a mood or activity."
    )

    favorites = list(dict.fromkeys(
        st.session_state.favorite_uris
    ))

    if favorites:
        st.caption(
            f"{len(favorites)} favorite song(s) selected "
            "in the Similar Songs tab."
        )
    else:
        st.info(
            "First select your favorite songs "
            "in the Similar Songs tab."
        )

    hybrid_mood = st.selectbox(
        "Choose your mood or activity",
        list(MOOD_PROFILES),
        key="hybrid_mood"
    )

    # Adjust similarity and mood importance.
    similarity_percent = st.slider(
        "Importance of song similarity (%)",
        min_value=0,
        max_value=100,
        value=60,
        step=10,
        key="hybrid_weight"
    )

    st.write(
        f"Song similarity: **{similarity_percent}%** | "
        f"Mood match: **{100 - similarity_percent}%**"
    )

    hybrid_count = st.select_slider(
        "How many songs?",
        options=[5, 10, 15],
        value=10,
        key="hybrid_count"
    )

    if st.button(
        "Generate Hybrid Playlist",
        key="generate_hybrid"
    ):
        if not favorites:
            st.warning(
                "Choose a favorite song in the Similar Songs tab."
            )

        else:
            try:
                st.session_state["hybrid_results"] = (
                    recommend_hybrid(
                        songs,
                        favorites,
                        hybrid_mood,
                        count=hybrid_count,
                        similarity_weight=similarity_percent / 100
                    )
                )

                st.session_state["hybrid_label"] = hybrid_mood

            except ValueError as error:
                st.error(str(error))

    hybrid_results = st.session_state.get(
        "hybrid_results"
    )

    if hybrid_results is not None:
        st.subheader("Your Hybrid Playlist")

        show_playlist(
            hybrid_results,
            "hybrid",
            "hybrid_playlist.csv"
        )


# TAB 4: EVALUATION
with tab_evaluation:
    st.subheader("Recommendation Score Comparison")

    hybrid_results = st.session_state.get(
        "hybrid_results"
    )

    if hybrid_results is not None and not hybrid_results.empty:
        st.write(
            "Compare the top five hybrid recommendations "
            "and their similarity, mood, and hybrid scores."
        )

        chart_data = hybrid_results.head(5).set_index(
            "Track Name"
        )

        
        
        # Show playlist summary.
        st.subheader("🎧 Playlist Overview")

        col1, col2, col3 = st.columns(3)

        col1.metric("Songs", len(hybrid_results))
        col2.metric(
            "Unique Artist Entries",
            hybrid_results["Artist Name(s)"].nunique()
        )
        col3.metric(
            "Duplicates",
            hybrid_results.duplicated(
                ["Track Name", "Artist Name(s)"]
            ).sum()
        )

        st.divider()
        st.subheader("🎯 Recommendation Scorecard")

        # Prepare scores for the heatmap.
        scores = chart_data[
            ["similarity_score", "mood_score", "hybrid_score"]
        ].rename(columns={
            "similarity_score": "Similarity",
            "mood_score": "Mood",
            "hybrid_score": "Hybrid"
        }).reset_index()

        scores = scores.melt(
            "Track Name", var_name="Method", value_name="Score"
        )

       
        # Create colored boxes for each score.
        chart = alt.Chart(scores).mark_rect().encode(
            x=alt.X(
                "Method:N",
                title=None,
                sort=["Similarity", "Mood", "Hybrid"],
                axis=alt.Axis(labelAngle=0)
            ),
            y=alt.Y(
                "Track Name:N",
                title=None,
                axis=alt.Axis(labelLimit=250)
            ),
            color=alt.Color(
                "Method:N",
                scale=alt.Scale(
                    domain=["Similarity", "Mood", "Hybrid"],
                    range=["#2563EB", "#C2410C", "#7E22CE"]
                ),
                legend=None
            ),
            tooltip=["Track Name", "Method", "Score"]
        )

        # Display the score inside each box.
        labels = alt.Chart(scores).mark_text(
            color="white",
            fontSize=15
        ).encode(
            x=alt.X(
                "Method:N",
                sort=["Similarity", "Mood", "Hybrid"]
            ),
            y="Track Name:N",
            text=alt.Text("Score:Q", format=".0f")
        )

        # Show the heatmap in Streamlit.
        st.altair_chart(
            (chart + labels).properties(height=350),
            use_container_width=True
        )

        st.caption(
            "Similarity measures audio resemblance. "
            "Mood measures the activity match. "
            "Hybrid combines both scores."
        )

    else:
        st.info(
            "Generate a Hybrid Playlist to see the chart."
        )

    # Evaluate playlist diversity and duplicates.
    st.subheader("Recommendation Evaluation")
        # Compare the three recommendation methods.
    st.subheader("Genre Filtering Evaluation")

    summary = pd.read_csv("genre_summary.csv")

    st.write("Comparison using 30 randomly selected songs.")
    st.dataframe(summary.round(4))

    st.subheader("Audio Similarity")
    st.bar_chart(summary.set_index("Method")["Average Distance"])
    st.caption("Lower distance means greater audio similarity.")

    st.subheader("Genre Diversity")
    st.bar_chart(summary.set_index("Method")["Unique Genres"])
    st.caption("Higher values indicate more diverse genre labels.")
        # Interpret the evaluation results.
    st.subheader("Key Findings")

    st.markdown("""
    - Genre family filtering achieved 37.1% lower average
      distance than exact-genre filtering.
    - Genre family filtering provided 2.87 times as many
      distinct genre labels as exact-genre filtering.
    - All three methods achieved 100% playlist completion.
    - Genre family filtering offers a balance between
      audio similarity and genre diversity.
    """)

    st.subheader("Limitations")

    st.write("""
    The evaluation is based on 30 randomly selected songs.
    Audio similarity does not necessarily reflect user satisfaction.
    """)

    evaluation = []

    for name, key in [
        ("Similar Songs", "similar_results"),
        ("Mood & Activity", "mood_results"),
        ("Hybrid", "hybrid_results")
    ]:
        results = st.session_state.get(key)

        if results is not None and not results.empty:
            scores = evaluate_playlist(results)
            scores["Method"] = name
            evaluation.append(scores)

    if evaluation:
        st.dataframe(
            evaluation,
            hide_index=True,
            use_container_width=True
        )

        st.caption(
            "Duplicates count repeated songs. "
            "Artist variety counts unique artist entries. "
            "Audio diversity measures variation across "
            "the seven audio features. Higher diversity "
            "does not always mean better recommendations."
        )

    else:
        st.info(
            "Generate playlists in the other tabs "
            "to see their evaluation."
        )


# TAB 5: GENRE TRENDS
# Question 1 from FINAL.ipynb. Two things we wanted to know: what the genre
# landscape on Spotify actually sounds like, and which audio features do the
# work of telling one genre from another.
#
# Anything that trains a model lives on the Genre Deep Dive page instead.
# Tab bodies in Streamlit all run on every rerun, even the ones nobody is
# looking at, so a random forest here would stall the whole app.
with tab_trends:
    st.subheader("What does Spotify sound like right now?")
    st.caption(
        "115,029 tracks across 143 genres, from the public Spotify dataset. "
        "Features are standardized: zero is an average song, +1 puts you a "
        "standard deviation above it."
    )

    if not GENRE_DATA_PATH.exists():
        st.error(
            "Run FINAL.ipynb first. Its last cell writes "
            "data/processed/genre_tracks.csv.gz, which this tab needs."
        )

    else:
        profiles, distances, importance, spread = get_genre_trends()
        all_genres = sorted(profiles.index)

        st.markdown(
            "**Short version.** The first thing that separates genres is "
            "volume and energy against quiet and acoustic. Danceability and "
            "speechiness split them again from there. And the label matters: "
            "*metalcore* promises a sound and delivers one, while *german* or "
            "*party* could be almost anything."
        )

        view = st.radio(
            "View",
            ["Sound profiles", "Genre map", "Head to head",
             "What separates genres"],
            horizontal=True,
            label_visibility="collapsed",
            key="trend_view"
        )

        picked = st.multiselect(
            "Genres to feature",
            all_genres,
            default=[
                genre for genre in DEFAULT_TREND_GENRES
                if genre in profiles.index
            ],
            help="Feeds the Sound profiles heatmap and the genre map.",
            key="trend_genres"
        )

        if view == "Sound profiles":
            if picked:
                st.plotly_chart(
                    plot_profile_heatmap(profiles, picked),
                    width="stretch", config=PLOTLY_CONFIG
                )

            else:
                st.info("Pick at least one genre above.")

        elif view == "Genre map":
            st.plotly_chart(
                plot_genre_map(profiles, highlight=picked or None),
                width="stretch", config=PLOTLY_CONFIG
            )
            st.caption(
                "Your picks are labelled in green. The grey dots behind "
                "them are the other 130-odd genres, left in for scale."
            )

        elif view == "Head to head":
            left, right = st.columns(2)
            index_a = all_genres.index("hip-hop") if "hip-hop" in all_genres else 0
            index_b = all_genres.index("pop") if "pop" in all_genres else 1
            genre_a = left.selectbox("Genre A", all_genres, index=index_a,
                                     key="trend_genre_a")
            genre_b = right.selectbox("Genre B", all_genres, index=index_b,
                                      key="trend_genre_b")

            if genre_a == genre_b:
                st.info("Pick two different genres to compare.")

            else:
                st.plotly_chart(
                    plot_genre_compare(profiles, genre_a, genre_b),
                    width="stretch", config=PLOTLY_CONFIG
                )

                near_a, near_b = st.columns(2)
                near_a.markdown(f"**Sounds closest to {genre_a}**")
                near_a.dataframe(
                    nearest_genres(distances, genre_a).round(2),
                    hide_index=True,
                    width="stretch"
                )
                near_b.markdown(f"**Sounds closest to {genre_b}**")
                near_b.dataframe(
                    nearest_genres(distances, genre_b).round(2),
                    hide_index=True,
                    width="stretch"
                )

        else:
            st.plotly_chart(
                plot_feature_importance(importance),
                width="stretch", config=PLOTLY_CONFIG
            )
            st.caption(
                "Tempo scores badly because this measures each feature by "
                "itself. Pair it with loudness and it starts to matter - the "
                "Deep Dive page shows that."
            )

            st.plotly_chart(plot_spread(spread), width="stretch", config=PLOTLY_CONFIG)

            ranked = genre_pairs_ranked(distances).round(2)
            similar, different = st.columns(2)
            similar.markdown("**Most similar genre pairs**")
            similar.dataframe(
                ranked.head(10),
                hide_index=True,
                width="stretch"
            )
            different.markdown("**Most different genre pairs**")
            different.dataframe(
                ranked.tail(10).iloc[::-1],
                hide_index=True,
                width="stretch"
            )

        st.info(
            "There is more in **Genre Deep Dive** in the sidebar: whether a "
            "classifier can name a genre from sound alone, which families the "
            "genres fall into on their own, and what a track title gives "
            "away. Give it a moment - it trains as it loads.",
            icon="\U0001f9ea"
        )
