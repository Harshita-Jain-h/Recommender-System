"""
Cold-Start Handling Module
---------------------------

This module handles users and movies for which there is
little or no rating history.

Strategies:

1. New User:
   Recommend popular movies with strong rating support.

2. New Movie:
   Use content-based genre information when rating
   history is unavailable.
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

RATINGS_PATH = os.path.join(
    PROCESSED_DIR,
    "clean_ratings.csv"
)


# ---------------------------------------------------------
# Load data
# ---------------------------------------------------------

def load_data():
    """
    Load cleaned movies and ratings.
    """

    if not os.path.exists(MOVIES_PATH):
        raise FileNotFoundError(
            f"Movie file not found:\n{MOVIES_PATH}"
        )

    if not os.path.exists(RATINGS_PATH):
        raise FileNotFoundError(
            f"Ratings file not found:\n{RATINGS_PATH}"
        )

    movies = pd.read_csv(
        MOVIES_PATH
    )

    ratings = pd.read_csv(
        RATINGS_PATH
    )

    return movies, ratings


# ---------------------------------------------------------
# Calculate movie popularity
# ---------------------------------------------------------

def calculate_movie_statistics(
    movies,
    ratings
):
    """
    Calculate rating count and average rating
    for every movie.
    """

    movie_statistics = (
        ratings
        .groupby("movieId")["rating"]
        .agg(
            rating_count="count",
            average_rating="mean"
        )
        .reset_index()
    )

    movie_statistics = movies[
        ["movieId", "title", "genres"]
    ].merge(
        movie_statistics,
        on="movieId",
        how="left"
    )

    movie_statistics[
        "rating_count"
    ] = movie_statistics[
        "rating_count"
    ].fillna(0)

    movie_statistics[
        "average_rating"
    ] = movie_statistics[
        "average_rating"
    ].fillna(0)

    return movie_statistics


# ---------------------------------------------------------
# New-user recommendations
# ---------------------------------------------------------

def get_new_user_recommendations(
    movies,
    ratings,
    number_of_recommendations=10,
    minimum_ratings=50
):
    """
    Generate recommendations for a new user.

    Movies must have at least minimum_ratings ratings.

    Movies are ranked using a weighted rating score.

    This prevents a movie with only one perfect rating
    from automatically becoming the top recommendation.
    """

    movie_statistics = (
        calculate_movie_statistics(
            movies,
            ratings
        )
    )

    # -----------------------------------------------------
    # Calculate global average rating
    # -----------------------------------------------------

    global_average = ratings[
        "rating"
    ].mean()

    # -----------------------------------------------------
    # Filter movies with enough ratings
    # -----------------------------------------------------

    popular_movies = movie_statistics[
        movie_statistics[
            "rating_count"
        ] >= minimum_ratings
    ].copy()

    if popular_movies.empty:
        return pd.DataFrame(
            columns=[
                "movieId",
                "title",
                "genres",
                "rating_count",
                "average_rating",
                "weighted_score"
            ]
        )

    # -----------------------------------------------------
    # Weighted rating
    # -----------------------------------------------------

    C = global_average

    m = minimum_ratings

    popular_movies[
        "weighted_score"
    ] = (
        (
            popular_movies[
                "rating_count"
            ]
            /
            (
                popular_movies[
                    "rating_count"
                ] + m
            )
        )
        *
        popular_movies[
            "average_rating"
        ]
        +
        (
            m
            /
            (
                popular_movies[
                    "rating_count"
                ] + m
            )
        )
        * C
    )

    # -----------------------------------------------------
    # Sort by weighted score
    # -----------------------------------------------------

    popular_movies = (
        popular_movies
        .sort_values(
            "weighted_score",
            ascending=False
        )
        .head(
            number_of_recommendations
        )
        .reset_index(drop=True)
    )

    return popular_movies


# ---------------------------------------------------------
# Create content similarity
# ---------------------------------------------------------

def create_content_similarity(
    movies
):
    """
    Create TF-IDF vectors and cosine similarity
    using movie genres.
    """

    if "genres_clean" not in movies.columns:
        raise ValueError(
            "genres_clean column is missing."
        )

    genre_text = (
        movies[
            "genres_clean"
        ]
        .fillna("")
        .astype(str)
    )

    vectorizer = TfidfVectorizer()

    tfidf_matrix = vectorizer.fit_transform(
        genre_text
    )

    similarity_matrix = cosine_similarity(
        tfidf_matrix
    )

    return similarity_matrix


# ---------------------------------------------------------
# New-item content-based recommendations
# ---------------------------------------------------------

def get_new_item_recommendations(
    movie_id,
    movies,
    similarity_matrix,
    number_of_recommendations=10
):
    """
    Find movies with similar genres for a movie
    with little or no rating history.
    """

    movie_matches = movies[
        movies["movieId"] == movie_id
    ]

    if movie_matches.empty:
        raise ValueError(
            f"Movie ID {movie_id} not found."
        )

    movie_index = movie_matches.index[0]

    similarity_scores = list(
        enumerate(
            similarity_matrix[
                movie_index
            ]
        )
    )

    # Remove the movie itself
    similarity_scores = [
        item
        for item in similarity_scores
        if item[0] != movie_index
    ]

    # Sort by similarity
    similarity_scores = sorted(
        similarity_scores,
        key=lambda x: x[1],
        reverse=True
    )

    top_movies = similarity_scores[
        :number_of_recommendations
    ]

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

    recommendations = (
        recommendations
        .reset_index(drop=True)
    )

    return recommendations


# ---------------------------------------------------------
# Check whether a user is cold-start
# ---------------------------------------------------------

def is_new_user(
    user_id,
    ratings
):
    """
    Determine whether a user has no rating history.
    """

    user_exists = (
        ratings[
            "userId"
        ] == user_id
    ).any()

    return not user_exists


# ---------------------------------------------------------
# Check whether a movie is cold-start
# ---------------------------------------------------------

def is_new_movie(
    movie_id,
    ratings
):
    """
    Determine whether a movie has no rating history.
    """

    movie_exists = (
        ratings[
            "movieId"
        ] == movie_id
    ).any()

    return not movie_exists


# ---------------------------------------------------------
# Main test
# ---------------------------------------------------------

if __name__ == "__main__":

    print("=" * 70)
    print("MOVIE RECOMMENDATION SYSTEM")
    print("STEP 14 - COLD-START HANDLING")
    print("=" * 70)

    # -----------------------------------------------------
    # Load data
    # -----------------------------------------------------

    print("\nLoading processed data...")

    movies, ratings = load_data()

    print(
        f"Movies loaded: "
        f"{len(movies)}"
    )

    print(
        f"Ratings loaded: "
        f"{len(ratings)}"
    )

    # -----------------------------------------------------
    # New-user test
    # -----------------------------------------------------

    print("\n" + "-" * 70)
    print("NEW USER COLD-START")
    print("-" * 70)

    new_user_id = 9999

    print(
        f"\nTesting user ID: "
        f"{new_user_id}"
    )

    if is_new_user(
        new_user_id,
        ratings
    ):

        print(
            "User does not have "
            "rating history."
        )

        print(
            "Applying popular-movie "
            "fallback..."
        )

        new_user_recommendations = (
            get_new_user_recommendations(
                movies,
                ratings,
                number_of_recommendations=10,
                minimum_ratings=50
            )
        )

        print(
            "\nRecommendations for new user:"
        )

        for index, row in (
            new_user_recommendations.iterrows()
        ):

            print(
                f"{index + 1}. "
                f"{row['title']} "
                f"| Average Rating: "
                f"{row['average_rating']:.2f} "
                f"| Ratings: "
                f"{int(row['rating_count'])}"
            )

    # -----------------------------------------------------
    # New-item test
    # -----------------------------------------------------

    print("\n" + "-" * 70)
    print("NEW ITEM COLD-START")
    print("-" * 70)

    # Choose a movie from the dataset for demonstration
    test_movie_id = int(
        movies.iloc[0]["movieId"]
    )

    test_movie_title = movies.iloc[0]["title"]

    print(
        f"\nTesting movie:"
        f" {test_movie_title}"
    )

    if is_new_movie(
        test_movie_id,
        ratings
    ):

        print(
            "Movie has no rating history."
        )

        print(
            "Applying content-based "
            "fallback..."
        )

    else:

        print(
            "Movie already has rating history."
        )

        print(
            "Content information is still "
            "available as a fallback."
        )

    # -----------------------------------------------------
    # Create content similarity
    # -----------------------------------------------------

    print(
        "\nCreating genre-based "
        "similarity..."
    )

    similarity_matrix = (
        create_content_similarity(
            movies
        )
    )

    print(
        "Content similarity created."
    )

    # -----------------------------------------------------
    # Show content fallback
    # -----------------------------------------------------

    new_item_recommendations = (
        get_new_item_recommendations(
            movie_id=test_movie_id,
            movies=movies,
            similarity_matrix=similarity_matrix,
            number_of_recommendations=5
        )
    )

    print(
        "\nSimilar movies using "
        "content information:"
    )

    for index, row in (
        new_item_recommendations.iterrows()
    ):

        print(
            f"{index + 1}. "
            f"{row['title']} "
            f"| Similarity: "
            f"{row['similarity_score']:.4f}"
        )

    # -----------------------------------------------------
    # Final status
    # -----------------------------------------------------

    print("\n" + "=" * 70)
    print("STEP 14 COMPLETED SUCCESSFULLY")
    print("=" * 70)