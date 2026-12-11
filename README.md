# Spotify-Playlist-Data-Analysis

## **LINK TO FINAL APP**: https://spotify-playlist-data-analysis.streamlit.app/

Music Analysis on a Spotify user's playlist

**Project Topic Ideas (9/2)**  
Link to Word File

**Project Proposal Working Doc (9/10)**  
Link to Word File

**Project Background Research Doc (9/17)**  
[Background Research Document](https://indiana-my.sharepoint.com/:w:/r/personal/atdiallo_iu_edu/Documents/Background%20Research.docx?d=w63ae4f78c12e4371b16ec3ce6adc6a65&csf=1&web=1&e=C7wnLc)

## Project Overview

This project analyzes Spotify songs using audio features to identify similarities, group songs into clusters, and recommend songs based on user preferences.

The project has three main parts:

1. **Data Analysis:** Explore and prepare Spotify audio features.
2. **Song Clustering:** Use K-Means clustering to group songs with similar audio characteristics.
3. **Song Recommendation:** Recommend songs based on audio similarity, mood, and user preferences.

**Who benefits.** Most streaming recommendations rely on what *other* people listen to, which pushes listeners toward already-popular songs and doesn't explain why a song was picked. Our tool recommends songs by how they *sound*, and lets the user control and see the reasons. It is useful for:

- **Everyday listeners** who want to discover music outside their usual bubble.
- **Small playlist curators** (for example a café, gym or campus radio station) who need mood-based playlists without a paid curation service. They can adjust the results and download the playlist as a CSV.

**What came out of it.**

- A public Streamlit app with five tabs and a Genre Deep Dive page.
- About 86,000 songs grouped into **6 sound clusters**, from high-energy and dark to low-energy and acoustic.
- **Genre-family filtering** gave 37.1% lower audio distance and about 2.87× more distinct genres than exact-genre filtering.
- **Acousticness and instrumentalness** are the features that best separate genres, and genres settle into roughly six to ten sound families.

## Data Description

### Raw data (`data/`)

| File | Rows | Source | Contents |
|---|---:|---|---|
| `14k Dataset Expansion.csv` | 114,000 | Public Spotify tracks dataset (114 genres × 1,000 tracks) | Track ID, name, artists, album, popularity, `track_genre`, audio features |
| `Amadou Music Taste Export.csv` | 1,663 | Personal Spotify playlist export (team member) | Track URI, name, artists, album, release date, popularity, artist genre tags, record label, audio features |
| `Logan Exported Data.csv` | 1,534 | Personal Spotify playlist export (team member) | Same columns as above |

### Cleaning

1. **Combined the three sources** and recorded each song's origin in a `Source` column (`Expansion`, `Amadou`, `Logan`).
2. **Dropped failed audio analyses.** A tempo of 0 BPM marks Spotify's "no measurement" record.
3. **Removed duplicate recordings by title and artist**, since the same song is often re-released under many Track URIs.
4. **Normalized genre labels** so `hip hop` and `hip-hop` count as the same genre (`utils/data_cleaning.py`).
5. **Scaled the 7 audio features to 0–1** with a fixed formula.
6. **Translated genre tags.** The personal songs' Spotify artist tags were mapped onto the 114 genres (`Amadou_Genre_Clustering.ipynb`).

### Processed data (`data/processed/`)

| File | Description |
|---|---|
| `songs_with_clusters.csv` | 86,206 unique songs (83,079 Expansion, 1,657 Amadou, 1,470 Logan) with scaled features and a sound cluster (0–5) |
| `song_genres.csv` | Track URI → genre label(s) |
| `genre_families.csv` | Each of the 114 genres' average sound and genre family |
| `genre_tracks.csv.gz` | 115,029-row track-by-genre table for the Genre Trends tab |
| `cluster_model.joblib` | The fitted K-Means model |

## Spotify Smart Playlist

We developed an interactive Streamlit application with five main features:

- **Similar Songs:** Select up to three favorite songs and generate 5, 10, or 15 recommendations using audio
  similarity, exact-genre filtering, or genre family filtering.
- **Mood & Activity:** Generate playlists for activities such as studying, working out, relaxing, and driving.
- **Hybrid Recommendations:** Combine song similarity and mood preferences using adjustable weights.
- **Evaluation:** Compare similarity, mood, and hybrid scores using an interactive heatmap. Evaluate duplicate songs, artist variety, and audio diversity.
- **Genre Trends:** See what Spotify actually sounds like right now. Sound profiles per genre, a map that puts similar genres next to each other, head-to-head comparisons, and a look at which labels describe a real sound.

The application also allows users to listen to recommended songs through Spotify and download playlists as CSV files.

### Recommendation Approach

Our recommendation system mainly uses **content-based filtering** based on seven Spotify audio features.

- **Similar Songs:** Uses K-Means clusters and Euclidean distance to recommend songs similar to the user's favorites.
- **Mood & Activity:** Uses rule-based scoring to recommend songs based on selected moods or activities.
- **Hybrid:** Combines similarity and mood scores using adjustable weights.

The system does not use collaborative filtering because it does not rely on other users' listening histories or ratings.
## Recommendation Methods

The recommendation system uses seven prepared Spotify audio features:

Danceability, Energy, Loudness, Speechiness, Acousticness, Instrumentalness, and Valence.

**Similar Songs** uses Euclidean distance and existing K-Means clusters to identify songs with similar audio characteristics.

**Mood & Activity** uses audio feature preferences to recommend songs for different activities.

**Hybrid Recommendations** combines similarity and mood scores to provide more personalized results.

## How to Run the Application

**1. Install the required libraries**

Open a terminal in the project folder and run:

`python -m pip install -r requirements.txt`

**2. Start the Streamlit application**

`python -m streamlit run app.py`

The application uses the processed dataset located at:

`data/processed/songs_with_clusters.csv`

The genre filtering options use the following datasets:

- `data/processed/song_genres.csv`
- `data/processed/genre_families.csv`


This file is created by `Original Independent Notebooks for Provenance/Amadou_Genre_Clustering.ipynb`, which translates every song's genre tags into one shared vocabulary (the expansion dataset's 114 genres). Re-run it after the sound clustering notebook whenever the data changes.

## Evaluation

The Evaluation tab compares recommendation methods using similarity scores, mood scores, and hybrid scores.

It also measures playlist diversity, artist variety, and duplicate recommendations.

An interactive Altair heatmap helps users compare recommendation scores across songs.

## Genre Trends and Deep Dive

The **Genre Trends** tab is our answer to Question 1 in `FINAL.ipynb`: how are
genres alike, and where do they part ways? It reads
`data/processed/genre_tracks.csv.gz`, which the notebook's last cell writes,
and calls `utils/genre_analysis.py` without modification. That matters more
than it sounds - the app and the notebook cannot drift apart, because there is
only one copy of the code that produces the numbers.

The model-based half sits on its own page, **Genre Deep Dive**
(`pages/1_Genre_Deep_Dive.py`, built on `utils/genre_ml.py`). It covers a
genre classifier, permutation importance, a family tree of genres, silhouette
scores, some NLP on track titles, and nearest-neighbour purity. We kept it off
the main tabs for a practical reason: Streamlit reruns every tab body on every
interaction, so a random forest living in a tab would train whether or not
anyone was looking at it.

What we found. Acousticness and instrumentalness tell you the most about a
genre, with energy and loudness close behind. Tempo looks useless on its own
but earns its place once it is combined with other features, and liveness
never does. Genres settle into somewhere between six and ten sound families.
And the name on the label is a decent predictor of whether the label means
anything: a genre named after a style holds together, while one named after a
country or an occasion usually does not.

### Chart design

Every chart in both views follows Cole Nussbaumer Knaflic's *Storytelling with
Data*. Titles state the finding rather than the topic. Context data stays grey
so the one thing worth noticing can carry colour. Series are labelled on the
data instead of in a legend, redundant axes and gridlines are gone, and bars
are ordered by the value they show.

The figures are also built to sit inside Streamlit rather than on top of it.
Backgrounds are transparent, so a chart inherits whichever theme the app is
running; the type stack is Streamlit's own; axis margins are computed from the
labels instead of hardcoded, which keeps long genre names from clipping on a
narrow window; and the Plotly toolbar is switched off, since nobody reading a
bar chart needs a lasso tool. The palette and the `_declutter`, `_takeaway`
and `_label` helpers are at the top of the chart section in
`utils/genre_analysis.py`.

## Technologies Used

| Tool | Purpose |
|---|---|
| **Python** | Main language for data processing, modelling and the app |
| **Pandas** | Loading, cleaning, merging, deduplicating and aggregating the song tables |
| **NumPy** | Numeric work: feature scaling, distances, scores |
| **SciPy** | Hierarchical clustering (genre family tree) and Spearman correlation |
| **Scikit-learn** | K-Means clustering, nearest neighbours, random forest, logistic regression, TF-IDF, permutation importance, silhouette scores |
| **K-Means clustering** | Grouping songs into 6 sound clusters for the Similar Songs recommender |
| **Plotly** | Genre Trends and Genre Deep Dive charts |
| **Streamlit** | The interactive web app (tabs, sliders, multipage layout) and its public hosting |
| **Altair** | Evaluation heatmap and score charts |
| **Jupyter Notebook** | Exploration, clustering and the final analysis (`FINAL.ipynb`) |
| **unittest** | Automated tests for the cleaning functions (`test_data_cleaning.py`) |
| **Git & GitHub** | Version control, branches, pull requests and issues for teamwork |


## Genre-Based Song Recommendations

The recommendation system now supports three options:

- **Audio Similarity Only:** Recommends songs based on audio features.
- **Same Genre:** Recommends songs that share a genre with the selected songs.
- **Similar Genre Family:** Recommends songs from related genre families.

### Data Integration

The genre clustering data was integrated into the recommendation system using Track URI and Genre. Multiple genre labels and families were preserved without introducing duplicate song records.

- Total unique tracks: 86,205
- Duplicate track URIs: 0
- Genre family coverage: 98.97%
- Tracks with missing genre families: 890

### Recommendation Evaluation

To evaluate the three methods, 30 songs with known genre families were randomly selected using a fixed random state of 42. Each method generated up to 10 recommendations per song, resulting in 90 recommendation experiments.
All three methods searched within the selected audio clusters.

| Method | Average Distance | Unique Genres | Completion Rate |
|---|---:|---:|---:|
| Audio only | 0.0814 | 9.93 | 100% |
| Same genre | 0.1399 | 3.53 | 100% |
| Genre family | 0.0880 | 10.13 | 100% |

### Findings

Genre family filtering achieved 37.1% lower average distance and approximately 2.87 times as many distinct genre labels compared to exact-genre filtering.

The results suggest that genre family filtering offers a balance between audio similarity and genre diversity.

### Limitations

The evaluation was conducted using 30 songs with known genre families. Euclidean distance measures audio similarity but does not necessarily reflect user satisfaction. Recommendations are also restricted to selected audio clusters.

### Reproducing the Evaluation

Run the following command:

`python evaluate_genres.py`

The evaluation generates two files:

- `genre_evaluation.csv`: Detailed experimental results.
- `genre_summary.csv`: Summary metrics used in Streamlit.

The comparison table and visualizations are available in the Evaluation tab of the application.

## Ethical Concerns

**1. Data privacy.**
- *Risk:* Two members' personal Spotify exports are in a public repository. Listening history can reveal religion, culture, language and mood, and the exports include a Spotify user ID in the `Added By` column.
- *Mitigation:* Both members agreed to share their data. Before a wider release, drop `Added By` and replace member names in `Source` with anonymous labels. The app does not collect or store users' own data.

**2. Where the data came from.**
- *Risk:* The expansion dataset was built for genre classification, with exactly 1,000 tracks per genre, so it doesn't reflect real listening. Its 114 genres under-represent some regions (only one African genre, `afrobeat`). Spotify's audio features are black-box estimates that we can't audit.
- *Mitigation:* We document these limits and present the features as estimates, not facts about a song.

**3. Measurement bias in genre labels.**
- *Risk:* Tags that don't match the 114 genres are dropped. Amadou's export loses 12.1% of its tags versus 4.1% for Logan's, and over half of those drops are African, Caribbean and Black American genres (zouk, kompa, soca, motown, new jack swing). Some songs end up with no genre and can't be recommended with the "same genre" filter.
- *Mitigation:* Keep unmatched tags as labels, add reviewed aliases where a real parent genre exists, and report drop rates per listener (see our GitHub issue).

**4. Aggregation bias in mood rules.**
- *Risk:* One rule set per mood applies to every genre. "Studying" rewards low speechiness and high instrumentalness, so classical and ambient fill study playlists while hip-hop, R&B, gospel and K-pop almost never appear.
- *Mitigation:* Score features relative to each genre family, make "no vocals" a user choice, and cap any single genre family's share of a playlist.

**5. Fairness to artists.**
- *Risk:* In a real product, exposure means streams and royalties, so under-recommending some genres harms those artists. Retraining on the app's own listening data would make the skew grow.
- *Mitigation:* Report exposure by genre family in the Evaluation tab, not just aggregate scores.

**6. Transparency.**
- *Risk:* Users may read a mood score as a judgment about the music, or "similar" as "you'll like it."
- *Mitigation:* The app explains each method, shows match scores, and lets users adjust weights and filters.

**Best case:** listeners and small curators get a transparent tool that helps them discover a wider range of music than popularity-driven apps.
**Worst case:** deployed unchanged, it could quietly narrow which cultures' music counts as "study" or "happy" music. That is why the mitigations above matter before any real deployment.

