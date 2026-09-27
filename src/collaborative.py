"""
Collaborative Filtering Recommendation Module
----------------------------------------------

This module implements user-based collaborative filtering.

The system:

1. Loads user ratings
2. Creates a user-item rating matrix
3. Calculates user similarity
4. Finds similar users
5. Generates movie recommendations

Unlike content-based filtering, this method does not
use movie genres. It uses user rating behavior.
"""

import os
import pandas as pd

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

RATINGS_PATH = os.path.join(
    PROCESSED_DIR,
    "clean_ratings.csv"
)

MOVIES_PATH = os.path.join(
    PROCESSED_DIR,
    "clean_movies.csv"
)


# ---------------------------------------------------------
# Load processed data
# ---------------------------------------------------------

def load_data():
    """
    Load cleaned ratings and movie datasets.

    Returns:
        ratings: pandas DataFrame
        movies: pandas DataFrame
    """

    if not os.path.exists(RATINGS_PATH):
        raise FileNotFoundError(
            f"Ratings file not found:\n{RATINGS_PATH}\n\n"
            "Please complete Step 6 first."
        )

    if not os.path.exists(MOVIES_PATH):
        raise FileNotFoundError(
            f"Movies file not found:\n{MOVIES_PATH}\n\n"
            "Please complete Step 6 first."
        )

    ratings = pd.read_csv(
        RATINGS_PATH
    )

    movies = pd.read_csv(
        MOVIES_PATH
    )

    return ratings, movies


# ---------------------------------------------------------
# Create user-item rating matrix
# ---------------------------------------------------------

def create_rating_matrix(ratings):
    """
    Create a user-item rating matrix.

    Rows    → Users
    Columns → Movies
    Values  → Ratings

    Missing ratings are represented by NaN.
    """

    rating_matrix = ratings.pivot_table(
        index="userId",
        columns="movieId",
        values="rating"
    )

    return rating_matrix


# ---------------------------------------------------------
# Calculate user similarity
# ---------------------------------------------------------

def calculate_user_similarity(rating_matrix):
    """
    Calculate cosine similarity between users.

    Missing ratings are temporarily filled with 0.

    Returns:
        user similarity matrix
    """

    filled_matrix = rating_matrix.fillna(0)

    similarity = cosine_similarity(
        filled_matrix
    )

    similarity_matrix = pd.DataFrame(
        similarity,
        index=rating_matrix.index,
        columns=rating_matrix.index
    )

    return similarity_matrix


# ---------------------------------------------------------
# Find similar users
# ---------------------------------------------------------

def get_similar_users(
    user_id,
    similarity_matrix,
    number_of_users=5
):
    """
    Find users most similar to the selected user.
    """

    if user_id not in similarity_matrix.index:
        raise ValueError(
            f"User ID {user_id} does not exist."
        )

    user_similarities = similarity_matrix.loc[
        user_id
    ]

    user_similarities = (
        user_similarities
        .drop(user_id)
        .sort_values(
            ascending=False
        )
    )

    return user_similarities.head(
        number_of_users
    )


# ---------------------------------------------------------
# Generate recommendations
# ---------------------------------------------------------

def get_collaborative_recommendations(
    user_id,
    rating_matrix,
    similarity_matrix,
    movies,
    number_of_recommendations=10,
    number_of_similar_users=5
):
    """
    Generate movie recommendations using
    user-based collaborative filtering.
    """

    # -----------------------------------------------------
    # Check user
    # -----------------------------------------------------

    if user_id not in rating_matrix.index:
        raise ValueError(
            f"User ID {user_id} does not exist."
        )

    # -----------------------------------------------------
    # Find similar users
    # -----------------------------------------------------

    similar_users = get_similar_users(
        user_id,
        similarity_matrix,
        number_of_similar_users
    )

    # -----------------------------------------------------
    # Movies already rated by target user
    # -----------------------------------------------------

    user_ratings = rating_matrix.loc[
        user_id
    ]

    rated_movies = user_ratings[
        user_ratings.notna()
    ].index

    # -----------------------------------------------------
    # Calculate recommendation scores
    # -----------------------------------------------------

    recommendation_scores = {}

    for similar_user_id, similarity_score in (
        similar_users.items()
    ):

        # Ignore users with zero similarity
        if similarity_score <= 0:
            continue

        similar_user_ratings = rating_matrix.loc[
            similar_user_id
        ]

        # Movies rated by similar user
        for movie_id, rating in (
            similar_user_ratings.dropna().items()
        ):

            # Do not recommend movies already rated
            if movie_id in rated_movies:
                continue

            if movie_id not in recommendation_scores:
                recommendation_scores[
                    movie_id
                ] = 0.0

            recommendation_scores[
                movie_id
            ] += (
                similarity_score * rating
            )

    # -----------------------------------------------------
    # No recommendations available
    # -----------------------------------------------------

    if not recommendation_scores:
        return pd.DataFrame(
            columns=[
                "movieId",
                "title",
                "genres",
                "recommendation_score"
            ]
        )

    # -----------------------------------------------------
    # Sort recommendations
    # -----------------------------------------------------

    sorted_recommendations = sorted(
        recommendation_scores.items(),
        key=lambda x: x[1],
        reverse=True
    )

    top_recommendations = (
        sorted_recommendations[
            :number_of_recommendations
        ]
    )

    # -----------------------------------------------------
    # Create recommendation DataFrame
    # -----------------------------------------------------

    recommendation_movie_ids = [
        movie_id
        for movie_id, score
        in top_recommendations
    ]

    recommendation_scores_list = [
        score
        for movie_id, score
        in top_recommendations
    ]

    recommendations = movies[
        movies["movieId"].isin(
            recommendation_movie_ids
        )
    ][
        ["movieId", "title", "genres"]
    ].copy()

    # Preserve recommendation order
    recommendations["recommendation_order"] = (
        recommendations["movieId"]
        .map(
            {
                movie_id: index
                for index, (
                    movie_id, score
                ) in enumerate(
                    top_recommendations
                )
            }
        )
    )

    recommendations["recommendation_score"] = (
        recommendations["movieId"]
        .map(
            dict(top_recommendations)
        )
    )

    recommendations = (
        recommendations
        .sort_values(
            "recommendation_order"
        )
        .drop(
            columns=["recommendation_order"]
        )
        .reset_index(drop=True)
    )

    return recommendations


# ---------------------------------------------------------
# Main test
# ---------------------------------------------------------

if __name__ == "__main__":

    print("=" * 70)
    print("MOVIE RECOMMENDATION SYSTEM")
    print("STEP 11 - COLLABORATIVE FILTERING")
    print("=" * 70)

    # -----------------------------------------------------
    # Load data
    # -----------------------------------------------------

    print("\nLoading processed data...")

    ratings, movies = load_data()

    print(
        f"Ratings loaded: {len(ratings)}"
    )

    print(
        f"Movies loaded: {len(movies)}"
    )

    # -----------------------------------------------------
    # Create rating matrix
    # -----------------------------------------------------

    print("\n" + "-" * 70)
    print("CREATING USER-ITEM RATING MATRIX")
    print("-" * 70)

    rating_matrix = create_rating_matrix(
        ratings
    )

    print(
        f"\nRating matrix shape: "
        f"{rating_matrix.shape}"
    )

    print(
        f"Number of users: "
        f"{rating_matrix.shape[0]}"
    )

    print(
        f"Number of movies: "
        f"{rating_matrix.shape[1]}"
    )

    # -----------------------------------------------------
    # Calculate user similarity
    # -----------------------------------------------------

    print("\n" + "-" * 70)
    print("CALCULATING USER SIMILARITY")
    print("-" * 70)

    similarity_matrix = (
        calculate_user_similarity(
            rating_matrix
        )
    )

    print(
        f"\nUser similarity matrix shape: "
        f"{similarity_matrix.shape}"
    )

    # -----------------------------------------------------
    # Test user
    # -----------------------------------------------------

    test_user = 1

    print("\n" + "-" * 70)
    print("SIMILAR USER TEST")
    print("-" * 70)

    print(
        f"\nTarget user: {test_user}"
    )

    similar_users = get_similar_users(
        test_user,
        similarity_matrix,
        number_of_users=5
    )

    print("\nMost similar users:")

    for user_id, score in (
        similar_users.items()
    ):

        print(
            f"User {user_id} "
            f"| Similarity: {score:.4f}"
        )

    # -----------------------------------------------------
    # Generate recommendations
    # -----------------------------------------------------

    print("\n" + "-" * 70)
    print("COLLABORATIVE RECOMMENDATIONS")
    print("-" * 70)

    recommendations = (
        get_collaborative_recommendations(
            user_id=test_user,
            rating_matrix=rating_matrix,
            similarity_matrix=similarity_matrix,
            movies=movies,
            number_of_recommendations=10,
            number_of_similar_users=5
        )
    )

    print(
        f"\nRecommendations for User "
        f"{test_user}:"
    )

    if recommendations.empty:

        print(
            "No recommendations available."
        )

    else:

        for index, row in (
            recommendations.iterrows()
        ):

            print(
                f"{index + 1}. "
                f"{row['title']} "
                f"| Score: "
                f"{row['recommendation_score']:.4f}"
            )

    # -----------------------------------------------------
    # Final status
    # -----------------------------------------------------

    print("\n" + "=" * 70)
    print("STEP 11 COMPLETED SUCCESSFULLY")
    print("=" * 70)