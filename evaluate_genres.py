import pandas as pd
from recommendation import load_songs, build_playlist, _genre_tags

songs = load_songs()

# Select 30 random songs with known genre families.
test_songs = songs[songs["Genre Family"].ne("")].sample(
    n=30, random_state=42
)

methods = ["Audio only", "Same genre", "Genre family"]
records = []

# Test each recommendation method.
for _, song in test_songs.iterrows():
    for method in methods:

        results = build_playlist(
            songs,
            [song["Track URI"]],
            count=10,
            same_genre=(method == "Same genre"),
            same_family=(method == "Genre family")
        )

        # Count unique genres in the recommendations.
        unique_genres = set()

        for genre in results["Genre"]:
            unique_genres.update(_genre_tags(genre))

        # Record evaluation metrics.
        records.append({
            "Song": song["Track Name"],
            "Method": method,
            "Average Distance": results["distance"].mean(),
            "Unique Genres": len(unique_genres),
            "Songs Returned": len(results),
            "Completion Rate": len(results) / 10 * 100
        })

evaluation = pd.DataFrame(records)

# Calculate average results for each method.
summary = evaluation.groupby("Method")[
    ["Average Distance", "Unique Genres",
     "Songs Returned", "Completion Rate"]
].mean()

print(summary.round(4).to_string())

# Save results for visualization.
evaluation.to_csv("genre_evaluation.csv", index=False)
summary.to_csv("genre_summary.csv")

# Evaluate potential representation bias.
genre_counts = songs["Genre"].apply(_genre_tags).explode().value_counts()

# Identify less represented genres.
rare_genres = set(
    genre_counts[genre_counts <= genre_counts.quantile(0.25)].index
)

bias_records = []

# Compare original and cross-cluster recommendations.
for _, song in test_songs.iterrows():
    for explore in [False, True]:

        results = build_playlist(
            songs,
            [song["Track URI"]],
            count=10,
            explore_clusters=explore
        )

        unique_genres = set()
        rare_count = 0

        for genre in results["Genre"]:
            tags = _genre_tags(genre)
            unique_genres.update(tags)

            if tags & rare_genres:
                rare_count += 1

        bias_records.append({
            "Method": "Cross-cluster" if explore else "Original",
            "Average Distance": results["distance"].mean(),
            "Unique Genres": len(unique_genres),
            "Rare Genre Songs": rare_count,
            "Outside Cluster": (
                results["Cluster"] != song["Cluster"]
            ).sum(),
            "Completion Rate": len(results) / 10 * 100
        })

# Summarize and save the results.
bias_evaluation = pd.DataFrame(bias_records)
bias_summary = bias_evaluation.groupby("Method").mean()

print("\nRepresentation Bias Evaluation:")
print(bias_summary.round(4).to_string())

bias_summary.to_csv("bias_summary.csv")