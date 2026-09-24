"""
Data Loading Module
-------------------

This module is responsible for loading the MovieLens dataset
used by the recommendation system.

Files used:
    data/movies.csv
    data/ratings.csv
"""

import os
import pandas as pd


# ---------------------------------------------------------
# Project paths
# ---------------------------------------------------------

# Get the root directory of the project.
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Define paths to the dataset files.
MOVIES_PATH = os.path.join(PROJECT_ROOT, "data", "movies.csv")
RATINGS_PATH = os.path.join(PROJECT_ROOT, "data", "ratings.csv")


# ---------------------------------------------------------
# Data loading function
# ---------------------------------------------------------

def load_data():
    """
    Load movies and ratings datasets.

    Returns:
        tuple:
            movies (DataFrame): Movie information.
            ratings (DataFrame): User rating information.
    """

    # Check whether movies.csv exists.
    if not os.path.exists(MOVIES_PATH):
        raise FileNotFoundError(
            f"Movie dataset not found at: {MOVIES_PATH}"
        )

    # Check whether ratings.csv exists.
    if not os.path.exists(RATINGS_PATH):
        raise FileNotFoundError(
            f"Ratings dataset not found at: {RATINGS_PATH}"
        )

    # Load CSV files into pandas DataFrames.
    movies = pd.read_csv(MOVIES_PATH)
    ratings = pd.read_csv(RATINGS_PATH)

    return movies, ratings


# ---------------------------------------------------------
# Data validation function
# ---------------------------------------------------------

def validate_data(movies, ratings):
    """
    Perform basic validation on the loaded datasets.

    Args:
        movies (DataFrame): Movie dataset.
        ratings (DataFrame): Rating dataset.

    Returns:
        bool: True if the required columns are present.
    """

    # Required columns in movies.csv
    required_movie_columns = {
        "movieId",
        "title",
        "genres"
    }

    # Required columns in ratings.csv
    required_rating_columns = {
        "userId",
        "movieId",
        "rating",
        "timestamp"
    }

    # Check movie columns.
    if not required_movie_columns.issubset(movies.columns):
        missing = required_movie_columns - set(movies.columns)
        raise ValueError(
            f"Missing movie columns: {missing}"
        )

    # Check rating columns.
    if not required_rating_columns.issubset(ratings.columns):
        missing = required_rating_columns - set(ratings.columns)
        raise ValueError(
            f"Missing rating columns: {missing}"
        )

    return True


# ---------------------------------------------------------
# Test the module directly
# ---------------------------------------------------------

if __name__ == "__main__":

    print("=" * 60)
    print("MOVIE RECOMMENDATION SYSTEM - DATA LOADER")
    print("=" * 60)

    # Load the datasets.
    movies, ratings = load_data()

    # Validate the datasets.
    validate_data(movies, ratings)

    print("\nDataset loaded successfully!")

    print("\nMovies dataset:")
    print(f"Rows: {movies.shape[0]}")
    print(f"Columns: {movies.shape[1]}")

    print("\nRatings dataset:")
    print(f"Rows: {ratings.shape[0]}")
    print(f"Columns: {ratings.shape[1]}")

    print("\nMovie columns:")
    print(list(movies.columns))

    print("\nRating columns:")
    print(list(ratings.columns))

    print("\nFirst 5 movies:")
    print(movies.head())

    print("\nFirst 5 ratings:")
    print(ratings.head())

    print("\n" + "=" * 60)
    print("DATA LOADING TEST COMPLETED")
    print("=" * 60)