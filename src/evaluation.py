"""
Model Evaluation Module
-----------------------

This module evaluates the SVD recommendation model
using:

1. RMSE - Root Mean Squared Error
2. MAE  - Mean Absolute Error

Training data is used to build the SVD model.

Test data is used only for evaluation.
"""

import os

import numpy as np
import pandas as pd

from scipy.sparse import csr_matrix
from scipy.sparse.linalg import svds

from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error
)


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

TEST_PATH = os.path.join(
    PROCESSED_DIR,
    "test_ratings.csv"
)


# ---------------------------------------------------------
# Load train and test data
# ---------------------------------------------------------

def load_train_test_data():
    """
    Load training and testing ratings.

    Returns:
        train_ratings
        test_ratings
    """

    if not os.path.exists(TRAIN_PATH):
        raise FileNotFoundError(
            f"Training file not found:\n{TRAIN_PATH}\n\n"
            "Please complete Step 8 first."
        )

    if not os.path.exists(TEST_PATH):
        raise FileNotFoundError(
            f"Testing file not found:\n{TEST_PATH}\n\n"
            "Please complete Step 8 first."
        )

    train_ratings = pd.read_csv(
        TRAIN_PATH
    )

    test_ratings = pd.read_csv(
        TEST_PATH
    )

    return (
        train_ratings,
        test_ratings
    )


# ---------------------------------------------------------
# Create rating matrix
# ---------------------------------------------------------

def create_rating_matrix(train_ratings):
    """
    Create user-item rating matrix from training data.

    Returns:
        rating_matrix
        user_ids
        movie_ids
    """

    rating_matrix = train_ratings.pivot_table(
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
    Train SVD on the training rating matrix.
    """

    sparse_matrix = csr_matrix(
        rating_matrix.values
    )

    max_factors = min(
        sparse_matrix.shape
    ) - 1

    number_of_factors = min(
        number_of_factors,
        max_factors
    )

    U, sigma, Vt = svds(
        sparse_matrix,
        k=number_of_factors
    )

    # Sort singular values from largest to smallest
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

    predicted_matrix = (
        U
        @ np.diag(sigma)
        @ Vt
    )

    return (
        predicted_matrix,
        user_ids_from_matrix(rating_matrix),
        movie_ids_from_matrix(rating_matrix)
    )


# ---------------------------------------------------------
# Get matrix IDs
# ---------------------------------------------------------

def user_ids_from_matrix(
    rating_matrix
):
    """Return user IDs from rating matrix."""

    return rating_matrix.index.to_numpy()


def movie_ids_from_matrix(
    rating_matrix
):
    """Return movie IDs from rating matrix."""

    return rating_matrix.columns.to_numpy()


# ---------------------------------------------------------
# Generate predictions for test data
# ---------------------------------------------------------

def predict_test_ratings(
    test_ratings,
    predicted_matrix,
    user_ids,
    movie_ids
):
    """
    Generate predicted ratings for test records.

    Only users and movies present in the training matrix
    can be predicted.
    """

    actual_ratings = []
    predicted_ratings = []

    skipped = 0

    user_index_map = {
        user_id: index
        for index, user_id
        in enumerate(user_ids)
    }

    movie_index_map = {
        movie_id: index
        for index, movie_id
        in enumerate(movie_ids)
    }

    for _, row in test_ratings.iterrows():

        user_id = row["userId"]
        movie_id = row["movieId"]
        actual_rating = row["rating"]

        # -------------------------------------------------
        # Check whether user exists in training matrix
        # -------------------------------------------------

        if user_id not in user_index_map:
            skipped += 1
            continue

        # -------------------------------------------------
        # Check whether movie exists in training matrix
        # -------------------------------------------------

        if movie_id not in movie_index_map:
            skipped += 1
            continue

        user_index = user_index_map[
            user_id
        ]

        movie_index = movie_index_map[
            movie_id
        ]

        predicted_rating = predicted_matrix[
            user_index,
            movie_index
        ]

        # Keep predictions within MovieLens range
        predicted_rating = np.clip(
            predicted_rating,
            0.5,
            5.0
        )

        actual_ratings.append(
            actual_rating
        )

        predicted_ratings.append(
            predicted_rating
        )

    return (
        np.array(actual_ratings),
        np.array(predicted_ratings),
        skipped
    )


# ---------------------------------------------------------
# Calculate RMSE
# ---------------------------------------------------------

def calculate_rmse(
    actual_ratings,
    predicted_ratings
):
    """
    Calculate Root Mean Squared Error.
    """

    return np.sqrt(
        mean_squared_error(
            actual_ratings,
            predicted_ratings
        )
    )


# ---------------------------------------------------------
# Calculate MAE
# ---------------------------------------------------------

def calculate_mae(
    actual_ratings,
    predicted_ratings
):
    """
    Calculate Mean Absolute Error.
    """

    return mean_absolute_error(
        actual_ratings,
        predicted_ratings
    )


# ---------------------------------------------------------
# Main evaluation
# ---------------------------------------------------------

if __name__ == "__main__":

    print("=" * 70)
    print("MOVIE RECOMMENDATION SYSTEM")
    print("STEP 13 - SVD MODEL EVALUATION")
    print("=" * 70)

    # -----------------------------------------------------
    # Load train/test data
    # -----------------------------------------------------

    print("\nLoading train and test data...")

    (
        train_ratings,
        test_ratings
    ) = load_train_test_data()

    print(
        f"Training ratings: "
        f"{len(train_ratings)}"
    )

    print(
        f"Testing ratings: "
        f"{len(test_ratings)}"
    )

    # -----------------------------------------------------
    # Create training matrix
    # -----------------------------------------------------

    print("\n" + "-" * 70)
    print("CREATING TRAINING RATING MATRIX")
    print("-" * 70)

    (
        rating_matrix,
        user_ids,
        movie_ids
    ) = create_rating_matrix(
        train_ratings
    )

    print(
        f"\nRating matrix shape: "
        f"{rating_matrix.shape}"
    )

    # -----------------------------------------------------
    # Train SVD
    # -----------------------------------------------------

    print("\n" + "-" * 70)
    print("TRAINING SVD MODEL")
    print("-" * 70)

    number_of_factors = 50

    print(
        f"\nLatent factors: "
        f"{number_of_factors}"
    )

    (
        predicted_matrix,
        user_ids,
        movie_ids
    ) = train_svd(
        rating_matrix,
        number_of_factors
    )

    print(
        "SVD model trained successfully."
    )

    # -----------------------------------------------------
    # Predict test ratings
    # -----------------------------------------------------

    print("\n" + "-" * 70)
    print("PREDICTING TEST RATINGS")
    print("-" * 70)

    (
        actual_ratings,
        predicted_ratings,
        skipped
    ) = predict_test_ratings(
        test_ratings,
        predicted_matrix,
        user_ids,
        movie_ids
    )

    print(
        f"\nTest ratings evaluated: "
        f"{len(actual_ratings)}"
    )

    print(
        f"Test ratings skipped: "
        f"{skipped}"
    )

    # -----------------------------------------------------
    # Calculate evaluation metrics
    # -----------------------------------------------------

    print("\n" + "-" * 70)
    print("CALCULATING EVALUATION METRICS")
    print("-" * 70)

    if len(actual_ratings) == 0:

        raise ValueError(
            "No test ratings could be evaluated."
        )

    rmse = calculate_rmse(
        actual_ratings,
        predicted_ratings
    )

    mae = calculate_mae(
        actual_ratings,
        predicted_ratings
    )

    # -----------------------------------------------------
    # Display results
    # -----------------------------------------------------

    print("\n" + "=" * 70)
    print("MODEL EVALUATION RESULTS")
    print("=" * 70)

    print(
        f"\nRMSE: {rmse:.4f}"
    )

    print(
        f"MAE:  {mae:.4f}"
    )

    print("\n" + "=" * 70)
    print("STEP 13 COMPLETED SUCCESSFULLY")
    print("=" * 70)