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

## Spotify Smart Playlist

We developed an interactive Streamlit application with five main features:

- **Similar Songs:** Select up to three favorite songs and generate 5, 10, or 15 similar song recommendations.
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

The **"Recommend from the same genre"** option uses song-level genre labels from:

`data/processed/song_genres.csv`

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

Python, Pandas, NumPy, SciPy, Scikit-learn, Plotly, Streamlit, Altair, and
K-Means clustering.
