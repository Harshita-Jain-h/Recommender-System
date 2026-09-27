"""
SVD Matrix Factorization Recommendation Module
-----------------------------------------------

This module implements Matrix Factorization using
Truncated Singular Value Decomposition (SVD).

The model learns latent factors from the user-movie
rating matrix.

Training data:
    data/processed/train_ratings.csv
"""

import os
import numpy as np
import pandas as pd

from scipy.sparse import csr_matrix
from scipy.sparse.linalg import svds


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

TRAIN_PATH = os.path.join(
    PROCESSED_DIR,
    "train_ratings.csv"
)


# ---------------------------------------------------------
# Load training ratings
# ---------------------------------------------------------

def load_training_ratings():
    """
    Load training ratings.

    Returns:
        pandas DataFrame
    """

    if not os.path.exists(TRAIN_PATH):
        raise FileNotFoundError(
            f"Training ratings file not found:\n"
            f"{TRAIN_PATH}\n\n"
            "Please complete Step 8 first."
        )

    ratings = pd.read_csv(
        TRAIN_PATH
    )

    return ratings


# ---------------------------------------------------------
# Create user-item matrix
# ---------------------------------------------------------

def create_rating_matrix(ratings):
    """
    Create a user-item rating matrix.

    Rows    → Users
    Columns → Movies
    Values  → Ratings

    Missing values are filled with 0.

    Returns:
        rating_matrix
        user_ids
        movie_ids
    """

    rating_matrix = ratings.pivot_table(
        index="userId",
        columns="movieId",
        values="rating",
        fill_value=0
    )

    user_ids = rating_matrix.index.to_numpy()

    movie_ids = rating_matrix.columns.to_numpy()

    return (
        rating_matrix,
        user_ids,
        movie_ids
    )


# ---------------------------------------------------------
# Train SVD model
# ---------------------------------------------------------

def train_svd(
    rating_matrix,
    number_of_factors=50
):
    """
    Train the SVD matrix factorization model.

    Parameters:
        rating_matrix:
            User-item rating matrix.

        number_of_factors:
            Number of latent factors.

    Returns:
        predicted_matrix
        U
        sigma
        Vt
    """

    # Convert DataFrame to sparse matrix
    sparse_matrix = csr_matrix(
        rating_matrix.values
    )

    # -----------------------------------------------------
    # Calculate maximum possible factors
    # -----------------------------------------------------

    max_factors = min(
        sparse_matrix.shape
    ) - 1

    if max_factors < 1:
        raise ValueError(
            "Rating matrix is too small for SVD."
        )

    number_of_factors = min(
        number_of_factors,
        max_factors
    )

    # -----------------------------------------------------
    # Perform SVD
    # -----------------------------------------------------

    U, sigma, Vt = svds(
        sparse_matrix,
        k=number_of_factors
    )

    # -----------------------------------------------------
    # Sort singular values in descending order
    # -----------------------------------------------------

    sorted_indices = np.argsort(
        sigma
    )[::-1]

    sigma = sigma[
        sorted_indices
    ]

    U = U[
        :,
        sorted_indices
    ]

    Vt = Vt[
        sorted_indices,
        :
    ]

    # -----------------------------------------------------
    # Reconstruct predicted ratings
    # -----------------------------------------------------

    predicted_matrix = (
        U
        @ np.diag(sigma)
        @ Vt
    )

    return (
        predicted_matrix,
        U,
        sigma,
        Vt
    )


# ---------------------------------------------------------
# Predict rating for user and movie
# ---------------------------------------------------------

def predict_rating(
    user_id,
    movie_id,
    predicted_matrix,
    user_ids,
    movie_ids
):
    """
    Predict a rating for a specific user and movie.
    """

    user_matches = np.where(
        user_ids == user_id
    )[0]

    movie_matches = np.where(
        movie_ids == movie_id
    )[0]

    if len(user_matches) == 0:
        raise ValueError(
            f"User ID {user_id} not found."
        )

    if len(movie_matches) == 0:
        raise ValueError(
            f"Movie ID {movie_id} not found."
        )

    user_index = user_matches[0]

    movie_index = movie_matches[0]

    predicted_rating = predicted_matrix[
        user_index,
        movie_index
    ]

    # Keep prediction within MovieLens rating range
    predicted_rating = np.clip(
        predicted_rating,
        0.5,
        5.0
    )

    return float(
        predicted_rating
    )


# ---------------------------------------------------------
# Generate recommendations
# ---------------------------------------------------------

def get_svd_recommendations(
    user_id,
    predicted_matrix,
    rating_matrix,
    movies,
    user_ids,
    movie_ids,
    number_of_recommendations=10
):
    """
    Generate movie recommendations using
    SVD predicted ratings.

    Movies already rated by the user are excluded.
    """

    # -----------------------------------------------------
    # Check user
    # -----------------------------------------------------

    user_matches = np.where(
        user_ids == user_id
    )[0]

    if len(user_matches) == 0:
        raise ValueError(
            f"User ID {user_id} not found."
        )

    user_index = user_matches[0]

    # -----------------------------------------------------
    # Get user's predicted ratings
    # -----------------------------------------------------

    predictions = predicted_matrix[
        user_index
    ]

    # -----------------------------------------------------
    # Find movies already rated
    # -----------------------------------------------------

    rated_movie_ids = set(
        rating_matrix.loc[
            user_id
        ][
            rating_matrix.loc[
                user_id
            ] > 0
        ].index
    )

    # -----------------------------------------------------
    # Create prediction table
    # -----------------------------------------------------

    prediction_data = []

    for movie_index, movie_id in enumerate(
        movie_ids
    ):

        # Skip movies already rated
        if movie_id in rated_movie_ids:
            continue

        predicted_rating = np.clip(
            predictions[movie_index],
            0.5,
            5.0
        )

        prediction_data.append(
            (
                movie_id,
                float(predicted_rating)
            )
        )

    # -----------------------------------------------------
    # Sort by predicted rating
    # -----------------------------------------------------

    prediction_data.sort(
        key=lambda x: x[1],
        reverse=True
    )

    top_predictions = prediction_data[
        :number_of_recommendations
    ]

    # -----------------------------------------------------
    # Create recommendation DataFrame
    # -----------------------------------------------------

    recommendation_ids = [
        movie_id
        for movie_id, score
        in top_predictions
    ]

    prediction_scores = {
        movie_id: score
        for movie_id, score
        in top_predictions
    }

    recommendations = movies[
        movies["movieId"].isin(
            recommendation_ids
        )
    ][
        ["movieId", "title", "genres"]
    ].copy()

    recommendations[
        "predicted_rating"
    ] = recommendations[
        "movieId"
    ].map(
        prediction_scores
    )

    # Preserve prediction order
    recommendations[
        "recommendation_order"
    ] = recommendations[
        "movieId"
    ].map(
        {
            movie_id: index
            for index, (
                movie_id, score
            ) in enumerate(
                top_predictions
            )
        }
    )

    recommendations = (
        recommendations
        .sort_values(
            "recommendation_order"
        )
        .drop(
            columns=[
                "recommendation_order"
            ]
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
    print("STEP 12 - MATRIX FACTORIZATION USING SVD")
    print("=" * 70)

    # -----------------------------------------------------
    # Load training data
    # -----------------------------------------------------

    print("\nLoading training ratings...")

    ratings = load_training_ratings()

    print(
        f"Training ratings loaded: "
        f"{len(ratings)}"
    )

    # -----------------------------------------------------
    # Load movies
    # -----------------------------------------------------

    movies_path = os.path.join(
        PROCESSED_DIR,
        "clean_movies.csv"
    )

    movies = pd.read_csv(
        movies_path
    )

    print(
        f"Movies loaded: "
        f"{len(movies)}"
    )

    # -----------------------------------------------------
    # Create rating matrix
    # -----------------------------------------------------

    print("\n" + "-" * 70)
    print("CREATING USER-ITEM RATING MATRIX")
    print("-" * 70)

    (
        rating_matrix,
        user_ids,
        movie_ids
    ) = create_rating_matrix(
        ratings
    )

    print(
        f"\nRating matrix shape: "
        f"{rating_matrix.shape}"
    )

    print(
        f"Users: "
        f"{len(user_ids)}"
    )

    print(
        f"Movies: "
        f"{len(movie_ids)}"
    )

    # -----------------------------------------------------
    # Train SVD
    # -----------------------------------------------------

    print("\n" + "-" * 70)
    print("TRAINING SVD MODEL")
    print("-" * 70)

    number_of_factors = 50

    print(
        f"\nNumber of latent factors: "
        f"{number_of_factors}"
    )

    (
        predicted_matrix,
        U,
        sigma,
        Vt
    ) = train_svd(
        rating_matrix,
        number_of_factors
    )

    print(
        "\nSVD training completed."
    )

    print(
        f"U matrix shape: {U.shape}"
    )

    print(
        f"Sigma shape: {sigma.shape}"
    )

    print(
        f"Vt matrix shape: {Vt.shape}"
    )

    print(
        f"Predicted rating matrix shape: "
        f"{predicted_matrix.shape}"
    )

    # -----------------------------------------------------
    # Test prediction
    # -----------------------------------------------------

    print("\n" + "-" * 70)
    print("SINGLE RATING PREDICTION")
    print("-" * 70)

    test_user = 1
    test_movie = 1

    predicted_rating = predict_rating(
        user_id=test_user,
        movie_id=test_movie,
        predicted_matrix=predicted_matrix,
        user_ids=user_ids,
        movie_ids=movie_ids
    )

    print(
        f"\nUser ID: {test_user}"
    )

    print(
        f"Movie ID: {test_movie}"
    )

    print(
        f"Predicted rating: "
        f"{predicted_rating:.4f}"
    )

    # -----------------------------------------------------
    # Generate recommendations
    # -----------------------------------------------------

    print("\n" + "-" * 70)
    print("SVD MOVIE RECOMMENDATIONS")
    print("-" * 70)

    recommendations = (
        get_svd_recommendations(
            user_id=test_user,
            predicted_matrix=predicted_matrix,
            rating_matrix=rating_matrix,
            movies=movies,
            user_ids=user_ids,
            movie_ids=movie_ids,
            number_of_recommendations=10
        )
    )

    print(
        f"\nRecommendations for User "
        f"{test_user}:"
    )

    for index, row in (
        recommendations.iterrows()
    ):

        print(
            f"{index + 1}. "
            f"{row['title']} "
            f"| Predicted Rating: "
            f"{row['predicted_rating']:.4f}"
        )

    # -----------------------------------------------------
    # Final status
    # -----------------------------------------------------

    print("\n" + "=" * 70)
    print("STEP 12 COMPLETED SUCCESSFULLY")
    print("=" * 70)