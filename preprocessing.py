"""
Data Preprocessing Module
-------------------------

This module cleans and prepares the MovieLens dataset
for the recommendation system.

Input:
    data/movies.csv
    data/ratings.csv

Output:
    data/processed/clean_movies.csv
    data/processed/clean_ratings.csv
"""

import os
import pandas as pd

#from src.data_loader import load_data
from data_loader import load_data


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


# ---------------------------------------------------------
# Create processed data directory
# ---------------------------------------------------------

def create_processed_directory():
    """
    Create the processed data directory if it does not exist.
    """

    os.makedirs(PROCESSED_DIR, exist_ok=True)


# ---------------------------------------------------------
# Check missing values
# ---------------------------------------------------------

def check_missing_values(movies, ratings):
    """
    Check for missing values in movies and ratings datasets.

    Returns:
        dictionary containing missing value information.
    """

    movie_missing = movies.isnull().sum()
    rating_missing = ratings.isnull().sum()

    return {
        "movies": movie_missing,
        "ratings": rating_missing
    }


# ---------------------------------------------------------
# Remove duplicate records
# ---------------------------------------------------------

def remove_duplicates(movies, ratings):
    """
    Remove duplicate rows from both datasets.

    Returns:
        cleaned movies and ratings DataFrames.
    """

    movies_clean = movies.drop_duplicates().copy()
    ratings_clean = ratings.drop_duplicates().copy()

    return movies_clean, ratings_clean


# ---------------------------------------------------------
# Validate ratings
# ---------------------------------------------------------

def validate_ratings(ratings):
    """
    Check whether ratings are within the expected MovieLens range.

    MovieLens ratings range from 0.5 to 5.0.
    """

    invalid_ratings = ratings[
        (ratings["rating"] < 0.5) |
        (ratings["rating"] > 5.0)
    ]

    return invalid_ratings


# ---------------------------------------------------------
# Clean movie genres
# ---------------------------------------------------------

def clean_genres(movies):
    """
    Clean the genres column.

    MovieLens stores multiple genres using '|'.

    Example:
        "Action|Adventure|Sci-Fi"

    becomes:

        "Action Adventure Sci-Fi"

    This format is useful for TF-IDF processing later.
    """

    movies_clean = movies.copy()

    # Replace missing genres with an empty string.
    movies_clean["genres"] = movies_clean["genres"].fillna("")

    # Replace the pipe separator with spaces.
    movies_clean["genres_clean"] = (
        movies_clean["genres"]
        .str.replace("|", " ", regex=False)
        .str.strip()
    )

    return movies_clean


# ---------------------------------------------------------
# Clean movie titles
# ---------------------------------------------------------

def clean_movie_titles(movies):
    """
    Clean movie title text.

    Removes unnecessary leading/trailing spaces.
    """

    movies_clean = movies.copy()

    movies_clean["title"] = (
        movies_clean["title"]
        .fillna("")
        .str.strip()
    )

    return movies_clean


# ---------------------------------------------------------
# Remove invalid records
# ---------------------------------------------------------

def remove_invalid_records(movies, ratings):
    """
    Remove records with missing essential information.

    Movies require:
        movieId
        title
        genres

    Ratings require:
        userId
        movieId
        rating
    """

    movies_clean = movies.dropna(
        subset=["movieId", "title", "genres"]
    ).copy()

    ratings_clean = ratings.dropna(
        subset=["userId", "movieId", "rating"]
    ).copy()

    return movies_clean, ratings_clean


# ---------------------------------------------------------
# Main preprocessing function
# ---------------------------------------------------------

def preprocess_data(movies, ratings):
    """
    Perform complete preprocessing on movies and ratings.

    Returns:
        cleaned_movies
        cleaned_ratings
    """

    print("\nStarting data preprocessing...")

    # Step 1: Remove duplicate records.
    movies_clean, ratings_clean = remove_duplicates(
        movies,
        ratings
    )

    # Step 2: Remove records with missing essential values.
    movies_clean, ratings_clean = remove_invalid_records(
        movies_clean,
        ratings_clean
    )

    # Step 3: Clean movie titles.
    movies_clean = clean_movie_titles(movies_clean)

    # Step 4: Clean movie genres.
    movies_clean = clean_genres(movies_clean)

    # Step 5: Remove ratings outside the valid range.
    invalid_ratings = validate_ratings(ratings_clean)

    if len(invalid_ratings) > 0:
        print(
            f"Removing {len(invalid_ratings)} invalid ratings..."
        )

        ratings_clean = ratings_clean[
            (ratings_clean["rating"] >= 0.5) &
            (ratings_clean["rating"] <= 5.0)
        ].copy()

    # Reset indexes after cleaning.
    movies_clean.reset_index(drop=True, inplace=True)
    ratings_clean.reset_index(drop=True, inplace=True)

    return movies_clean, ratings_clean


# ---------------------------------------------------------
# Save processed datasets
# ---------------------------------------------------------

def save_processed_data(movies, ratings):
    """
    Save cleaned datasets to data/processed/.
    """

    create_processed_directory()

    movies_path = os.path.join(
        PROCESSED_DIR,
        "clean_movies.csv"
    )

    ratings_path = os.path.join(
        PROCESSED_DIR,
        "clean_ratings.csv"
    )

    movies.to_csv(
        movies_path,
        index=False
    )

    ratings.to_csv(
        ratings_path,
        index=False
    )

    return movies_path, ratings_path


# ---------------------------------------------------------
# Main test
# ---------------------------------------------------------

if __name__ == "__main__":

    print("=" * 60)
    print("MOVIE RECOMMENDATION SYSTEM - DATA PREPROCESSING")
    print("=" * 60)

    # Load raw data.
    movies, ratings = load_data()

    print("\nRaw dataset information:")

    print(f"Movies rows: {len(movies)}")
    print(f"Ratings rows: {len(ratings)}")

    # -----------------------------------------------------
    # Check missing values
    # -----------------------------------------------------

    print("\n" + "-" * 60)
    print("CHECKING MISSING VALUES")
    print("-" * 60)

    missing_values = check_missing_values(
        movies,
        ratings
    )

    print("\nMovies missing values:")
    print(missing_values["movies"])

    print("\nRatings missing values:")
    print(missing_values["ratings"])

    # -----------------------------------------------------
    # Check duplicates
    # -----------------------------------------------------

    print("\n" + "-" * 60)
    print("CHECKING DUPLICATES")
    print("-" * 60)

    movie_duplicates = movies.duplicated().sum()
    rating_duplicates = ratings.duplicated().sum()

    print(f"Duplicate movie rows: {movie_duplicates}")
    print(f"Duplicate rating rows: {rating_duplicates}")

    # -----------------------------------------------------
    # Check ratings
    # -----------------------------------------------------

    print("\n" + "-" * 60)
    print("CHECKING RATINGS")
    print("-" * 60)

    print(
        f"Minimum rating: {ratings['rating'].min()}"
    )

    print(
        f"Maximum rating: {ratings['rating'].max()}"
    )

    print(
        f"Average rating: {ratings['rating'].mean():.2f}"
    )

    invalid_ratings = validate_ratings(ratings)

    print(
        f"Invalid ratings: {len(invalid_ratings)}"
    )

    # -----------------------------------------------------
    # Preprocess
    # -----------------------------------------------------

    print("\n" + "-" * 60)
    print("PREPROCESSING DATA")
    print("-" * 60)

    clean_movies, clean_ratings = preprocess_data(
        movies,
        ratings
    )

    # -----------------------------------------------------
    # Save processed data
    # -----------------------------------------------------

    movies_path, ratings_path = save_processed_data(
        clean_movies,
        clean_ratings
    )

    # -----------------------------------------------------
    # Final information
    # -----------------------------------------------------

    print("\n" + "-" * 60)
    print("PREPROCESSING COMPLETED")
    print("-" * 60)

    print(
        f"\nClean movies rows: {len(clean_movies)}"
    )

    print(
        f"Clean ratings rows: {len(clean_ratings)}"
    )

    print("\nClean movie columns:")
    print(list(clean_movies.columns))

    print("\nClean rating columns:")
    print(list(clean_ratings.columns))

    print("\nExample of cleaned genres:")

    print(
        clean_movies[
            ["title", "genres", "genres_clean"]
        ].head()
    )

    print("\nProcessed files saved to:")

    print(movies_path)
    print(ratings_path)

    print("\n" + "=" * 60)
    #print("STEP 6 COMPLETED SUCCESSFULLY")
    print("=" * 60)