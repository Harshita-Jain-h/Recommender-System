"""
Content-Based Recommendation Module
------------------------------------

This module implements content-based movie recommendation
using:

1. Movie genres
2. TF-IDF
3. Cosine similarity

The system finds movies that have similar genre profiles.
"""

import os
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# ---------------------------------------------------------
# Project paths
# ---------------------------------------------------------

PROJECT_ROOT = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

PROCESSED_DIR = os.path.join(
    PROJECT_ROOT,
    "data",
    "processed"
)

MOVIES_PATH = os.path.join(
    PROCESSED_DIR,
    "clean_movies.csv"
)


# ---------------------------------------------------------
# Load processed movie data
# ---------------------------------------------------------

def load_processed_movies():
    """
    Load the cleaned movie dataset.

    Returns:
        pandas DataFrame
    """

    if not os.path.exists(MOVIES_PATH):
        raise FileNotFoundError(
            f"Processed movie file not found:\n{MOVIES_PATH}\n\n"
            "Please complete Step 6 first."
        )

    movies = pd.read_csv(MOVIES_PATH)

    return movies


# ---------------------------------------------------------
# Prepare genre text
# ---------------------------------------------------------

def prepare_genre_text(movies):
    """
    Prepare movie genre text for TF-IDF.
    """

    if "genres_clean" not in movies.columns:
        raise ValueError(
            "genres_clean column is missing."
        )

    genre_text = (
        movies["genres_clean"]
        .fillna("")
        .astype(str)
        .str.strip()
    )

    return genre_text.tolist()


# ---------------------------------------------------------
# Create TF-IDF matrix
# ---------------------------------------------------------

def create_tfidf_matrix(movies):
    """
    Convert movie genres into TF-IDF vectors.

    Returns:
        vectorizer:
            Fitted TfidfVectorizer.

        tfidf_matrix:
            Sparse TF-IDF matrix.
    """

    genre_text = prepare_genre_text(
        movies
    )

    vectorizer = TfidfVectorizer(
        lowercase=True,
        stop_words=None
    )

    tfidf_matrix = vectorizer.fit_transform(
        genre_text
    )

    return vectorizer, tfidf_matrix


# ---------------------------------------------------------
# Calculate cosine similarity
# ---------------------------------------------------------

def calculate_cosine_similarity(tfidf_matrix):
    """
    Calculate cosine similarity between all movies.

    Returns:
        cosine similarity matrix.
    """

    similarity_matrix = cosine_similarity(
        tfidf_matrix
    )

    return similarity_matrix


# ---------------------------------------------------------
# Get movie recommendations
# ---------------------------------------------------------

def get_movie_recommendations(
    movie_title,
    movies,
    similarity_matrix,
    number_of_recommendations=10
):
    """
    Find movies similar to the selected movie.

    Parameters:
        movie_title:
            Name of the movie selected by the user.

        movies:
            Movie DataFrame.

        similarity_matrix:
            Cosine similarity matrix.

        number_of_recommendations:
            Number of movies to return.

    Returns:
        DataFrame containing recommended movies.
    """

    # -----------------------------------------------------
    # Find selected movie
    # -----------------------------------------------------

    matching_movies = movies[
        movies["title"].str.lower()
        == movie_title.lower()
    ]

    if matching_movies.empty:
        raise ValueError(
            f"Movie not found: {movie_title}"
        )

    # Get index of selected movie
    movie_index = matching_movies.index[0]

    # -----------------------------------------------------
    # Get similarity scores
    # -----------------------------------------------------

    similarity_scores = list(
        enumerate(
            similarity_matrix[movie_index]
        )
    )

    # -----------------------------------------------------
    # Sort movies by similarity
    # -----------------------------------------------------

    similarity_scores = sorted(
        similarity_scores,
        key=lambda x: x[1],
        reverse=True
    )

    # -----------------------------------------------------
    # Remove the selected movie itself
    # -----------------------------------------------------

    similarity_scores = [
        item
        for item in similarity_scores
        if item[0] != movie_index
    ]

    # -----------------------------------------------------
    # Select top recommendations
    # -----------------------------------------------------

    top_movies = similarity_scores[
        :number_of_recommendations
    ]

    # -----------------------------------------------------
    # Create recommendation DataFrame
    # -----------------------------------------------------

    recommendation_indices = [
        index
        for index, score in top_movies
    ]

    recommendation_scores = [
        score
        for index, score in top_movies
    ]

    recommendations = movies.iloc[
        recommendation_indices
    ][
        ["movieId", "title", "genres"]
    ].copy()

    recommendations[
        "similarity_score"
    ] = recommendation_scores

    recommendations = recommendations.reset_index(
        drop=True
    )

    return recommendations


# ---------------------------------------------------------
# Main test
# ---------------------------------------------------------

if __name__ == "__main__":

    print("=" * 70)
    print("MOVIE RECOMMENDATION SYSTEM")
    print("STEP 10 - COSINE SIMILARITY")
    print("=" * 70)

    # -----------------------------------------------------
    # Load movie data
    # -----------------------------------------------------

    print("\nLoading processed movie data...")

    movies = load_processed_movies()

    print(
        f"Movies loaded: {len(movies)}"
    )

    # -----------------------------------------------------
    # Create TF-IDF matrix
    # -----------------------------------------------------

    print("\n" + "-" * 70)
    print("CREATING TF-IDF MATRIX")
    print("-" * 70)

    vectorizer, tfidf_matrix = (
        create_tfidf_matrix(
            movies
        )
    )

    print(
        f"TF-IDF matrix shape: "
        f"{tfidf_matrix.shape}"
    )

    # -----------------------------------------------------
    # Calculate cosine similarity
    # -----------------------------------------------------

    print("\n" + "-" * 70)
    print("CALCULATING COSINE SIMILARITY")
    print("-" * 70)

    similarity_matrix = (
        calculate_cosine_similarity(
            tfidf_matrix
        )
    )

    print(
        f"Similarity matrix shape: "
        f"{similarity_matrix.shape}"
    )

    # -----------------------------------------------------
    # Test recommendation
    # -----------------------------------------------------

    test_movie = "Toy Story (1995)"

    print("\n" + "-" * 70)
    print("MOVIE RECOMMENDATION TEST")
    print("-" * 70)

    print(
        f"\nSelected movie: {test_movie}"
    )

    recommendations = get_movie_recommendations(
        movie_title=test_movie,
        movies=movies,
        similarity_matrix=similarity_matrix,
        number_of_recommendations=10
    )

    print("\nRecommended movies:")

    for index, row in recommendations.iterrows():

        print(
            f"{index + 1}. "
            f"{row['title']} "
            f"| Similarity: "
            f"{row['similarity_score']:.4f}"
        )

    # -----------------------------------------------------
    # Display complete table
    # -----------------------------------------------------

    print("\n" + "-" * 70)
    print("RECOMMENDATION DETAILS")
    print("-" * 70)

    print(
        recommendations.to_string(
            index=False
        )
    )

    print("\n" + "=" * 70)
    #print("STEP 10 COMPLETED SUCCESSFULLY")
    print("=" * 70)