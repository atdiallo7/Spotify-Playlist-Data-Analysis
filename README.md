# Spotify-Playlist-Data-Analysis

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

We developed an interactive Streamlit application with four main features:

- **Similar Songs:** - **Similar Songs:** Select up to three favorite songs and generate 5, 10, or 15 recommendations using audio
  similarity, exact-genre filtering, or genre family filtering.
- **Mood & Activity:** Generate playlists for activities such as studying, working out, relaxing, and driving.
- **Hybrid Recommendations:** Combine song similarity and mood preferences using adjustable weights.
- **Evaluation:** Compare similarity, mood, and hybrid scores using an interactive heatmap. Evaluate duplicate songs, artist variety, and audio diversity.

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

## Technologies Used

Python, Pandas, NumPy, Scikit-learn, Streamlit, Altair, and K-Means clustering.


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
