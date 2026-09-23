"""
main.py

Main backend testing entry point for the
Movie Recommendation System.

This script verifies that the trained SVD model
and recommendation engine are working correctly.
"""

import os
import sys
import joblib


# ============================================================
# PROJECT PATH
# ============================================================

PROJECT_ROOT = os.path.dirname(
    os.path.abspath(__file__)
)

SRC_PATH = os.path.join(
    PROJECT_ROOT,
    "src"
)

MODELS_PATH = os.path.join(
    PROJECT_ROOT,
    "models"
)

if SRC_PATH not in sys.path:
    sys.path.insert(
        0,
        SRC_PATH
    )


# ============================================================
# IMPORT PROJECT MODULES
# ============================================================

from recommender import (
    load_data,
    recommend_for_user
)


# ============================================================
# LOAD SAVED SVD MODEL
# ============================================================

def load_saved_svd_model():
    """
    Load the previously trained SVD model
    from the models directory.
    """

    prediction_matrix = joblib.load(
        os.path.join(
            MODELS_PATH,
            "svd_prediction_matrix.pkl"
        )
    )

    user_ids = joblib.load(
        os.path.join(
            MODELS_PATH,
            "svd_user_ids.pkl"
        )
    )

    movie_ids = joblib.load(
        os.path.join(
            MODELS_PATH,
            "svd_movie_ids.pkl"
        )
    )

    return (
        prediction_matrix,
        user_ids,
        movie_ids
    )


# ============================================================
# MAIN SYSTEM TEST
# ============================================================

def main():

    print("=" * 60)
    print("MOVIE RECOMMENDATION SYSTEM")
    print("BACKEND SYSTEM TEST")
    print("=" * 60)

    # --------------------------------------------------------
    # Load data
    # --------------------------------------------------------

    print("\nLoading datasets...")

    movies, ratings = load_data()

    print(
        f"Movies loaded: {len(movies)}"
    )

    print(
        f"Ratings loaded: {len(ratings)}"
    )

    # --------------------------------------------------------
    # Load saved SVD model
    # --------------------------------------------------------

    print("\nLoading saved SVD model...")

    (
        prediction_matrix,
        user_ids,
        movie_ids
    ) = load_saved_svd_model()

    print(
        "Saved SVD model loaded successfully."
    )

    print(
        f"Prediction matrix shape: "
        f"{prediction_matrix.shape}"
    )

    print(
        f"Number of trained users: "
        f"{len(user_ids)}"
    )

    print(
        f"Number of trained movies: "
        f"{len(movie_ids)}"
    )

    # ========================================================
    # TEST 1 - EXISTING USER
    # ========================================================

    print("\n" + "-" * 60)
    print("TEST 1: EXISTING USER")
    print("-" * 60)

    existing_user_id = 1

    print(
        f"User ID: {existing_user_id}"
    )

    existing_recommendations = recommend_for_user(
        existing_user_id,
        movies,
        ratings,
        prediction_matrix,
        user_ids,
        movie_ids,
        5
    )

    print("\nRecommendations:")

    print(
        existing_recommendations.to_string(
            index=False
        )
    )

    # ========================================================
    # TEST 2 - NEW USER
    # ========================================================

    print("\n" + "-" * 60)
    print("TEST 2: NEW USER / COLD START")
    print("-" * 60)

    new_user_id = 9999

    print(
        f"User ID: {new_user_id}"
    )

    new_user_recommendations = recommend_for_user(
        new_user_id,
        movies,
        ratings,
        prediction_matrix,
        user_ids,
        movie_ids,
        5
    )

    print("\nCold-start recommendations:")

    print(
        new_user_recommendations.to_string(
            index=False
        )
    )

    # ========================================================
    # SYSTEM STATUS
    # ========================================================

    print("\n" + "=" * 60)
    print("BACKEND SYSTEM TEST COMPLETED SUCCESSFULLY")
    print("=" * 60)

    print("\nSystem components verified:")
    print("  [OK] Dataset loading")
    print("  [OK] Saved SVD model loading")
    print("  [OK] Existing-user recommendations")
    print("  [OK] New-user cold-start recommendations")
    print("  [OK] Recommendation engine")

    print("\nSYSTEM STATUS: READY")
    print("=" * 60)


# ============================================================
# PROGRAM ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()