"""
Data Exploration Module
-----------------------

This module performs exploratory data analysis on the
MovieLens dataset.

It analyzes:
    - Number of users
    - Number of movies
    - Number of ratings
    - Rating statistics
    - Most rated movies
    - Average movie ratings
    - Genre frequency
    - Rating distribution
    - Dataset sparsity
"""

import os
import pandas as pd
import matplotlib.pyplot as plt

from data_loader import load_data


# ---------------------------------------------------------
# Project paths
# ---------------------------------------------------------

PROJECT_ROOT = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

FIGURES_DIR = os.path.join(
    PROJECT_ROOT,
    "data",
    "figures"
)


# ---------------------------------------------------------
# Create figures directory
# ---------------------------------------------------------

def create_figures_directory():
    """
    Create the directory used for saving analysis charts.
    """

    os.makedirs(FIGURES_DIR, exist_ok=True)


# ---------------------------------------------------------
# Basic dataset information
# ---------------------------------------------------------

def get_basic_statistics(movies, ratings):
    """
    Calculate basic statistics about the dataset.

    Returns:
        dictionary containing dataset statistics.
    """

    statistics = {}

    statistics["number_of_movies"] = movies["movieId"].nunique()

    statistics["number_of_users"] = ratings["userId"].nunique()

    statistics["number_of_ratings"] = len(ratings)

    statistics["average_rating"] = ratings["rating"].mean()

    statistics["minimum_rating"] = ratings["rating"].min()

    statistics["maximum_rating"] = ratings["rating"].max()

    return statistics


# ---------------------------------------------------------
# Rating statistics
# ---------------------------------------------------------

def get_rating_statistics(ratings):
    """
    Return descriptive statistics for movie ratings.
    """

    return ratings["rating"].describe()


# ---------------------------------------------------------
# Most rated movies
# ---------------------------------------------------------

def get_most_rated_movies(movies, ratings, top_n=10):
    """
    Find movies that received the highest number of ratings.

    Args:
        movies: Movie DataFrame.
        ratings: Ratings DataFrame.
        top_n: Number of movies to return.

    Returns:
        DataFrame containing the most rated movies.
    """

    rating_counts = (
        ratings.groupby("movieId")
        .size()
        .reset_index(name="rating_count")
    )

    result = (
        rating_counts
        .merge(
            movies[["movieId", "title"]],
            on="movieId",
            how="left"
        )
        .sort_values(
            "rating_count",
            ascending=False
        )
        .head(top_n)
    )

    return result


# ---------------------------------------------------------
# Highest average-rated movies
# ---------------------------------------------------------

def get_highest_rated_movies(
    movies,
    ratings,
    top_n=10,
    minimum_ratings=50
):
    """
    Find movies with the highest average ratings.

    A minimum number of ratings is required so that movies
    with only one or two ratings do not dominate the results.
    """

    movie_stats = (
        ratings.groupby("movieId")
        .agg(
            average_rating=("rating", "mean"),
            rating_count=("rating", "count")
        )
        .reset_index()
    )

    movie_stats = movie_stats[
        movie_stats["rating_count"] >= minimum_ratings
    ]

    result = (
        movie_stats
        .merge(
            movies[["movieId", "title"]],
            on="movieId",
            how="left"
        )
        .sort_values(
            "average_rating",
            ascending=False
        )
        .head(top_n)
    )

    return result


# ---------------------------------------------------------
# Genre analysis
# ---------------------------------------------------------

def get_genre_statistics(movies):
    """
    Count the number of movies belonging to each genre.
    """

    genre_data = (
        movies["genres"]
        .fillna("")
        .str.split("|")
        .explode()
    )

    genre_counts = (
        genre_data
        .value_counts()
        .reset_index()
    )

    genre_counts.columns = [
        "genre",
        "movie_count"
    ]

    # Remove empty genre values.
    genre_counts = genre_counts[
        genre_counts["genre"] != ""
    ]

    return genre_counts


# ---------------------------------------------------------
# Dataset sparsity
# ---------------------------------------------------------

def calculate_sparsity(movies, ratings):
    """
    Calculate the sparsity of the user-movie rating matrix.

    Sparsity represents the percentage of user-movie
    combinations for which no rating exists.
    """

    number_of_users = ratings["userId"].nunique()

    number_of_movies = movies["movieId"].nunique()

    total_possible_ratings = (
        number_of_users * number_of_movies
    )

    actual_ratings = len(ratings)

    sparsity = (
        1 -
        (actual_ratings / total_possible_ratings)
    ) * 100

    return sparsity


# ---------------------------------------------------------
# Plot rating distribution
# ---------------------------------------------------------

def plot_rating_distribution(ratings):
    """
    Create and save a histogram of movie ratings.
    """

    create_figures_directory()

    plt.figure(figsize=(8, 5))

    plt.hist(
        ratings["rating"],
        bins=10,
        edgecolor="black"
    )

    plt.title("Movie Rating Distribution")

    plt.xlabel("Rating")

    plt.ylabel("Number of Ratings")

    plt.tight_layout()

    path = os.path.join(
        FIGURES_DIR,
        "rating_distribution.png"
    )

    plt.savefig(path)

    plt.close()

    return path


# ---------------------------------------------------------
# Plot genre distribution
# ---------------------------------------------------------

def plot_genre_distribution(movies):
    """
    Create and save a bar chart showing movie counts
    by genre.
    """

    create_figures_directory()

    genre_counts = get_genre_statistics(movies)

    top_genres = genre_counts.head(15)

    plt.figure(figsize=(10, 6))

    plt.bar(
        top_genres["genre"],
        top_genres["movie_count"]
    )

    plt.title("Top Movie Genres")

    plt.xlabel("Genre")

    plt.ylabel("Number of Movies")

    plt.xticks(rotation=45)

    plt.tight_layout()

    path = os.path.join(
        FIGURES_DIR,
        "genre_distribution.png"
    )

    plt.savefig(path)

    plt.close()

    return path


# ---------------------------------------------------------
# Plot most rated movies
# ---------------------------------------------------------

def plot_most_rated_movies(movies, ratings):
    """
    Create and save a chart of the most rated movies.
    """

    create_figures_directory()

    most_rated = get_most_rated_movies(
        movies,
        ratings,
        top_n=10
    )

    # Shorten titles for chart readability.
    titles = most_rated["title"].str.slice(0, 30)

    plt.figure(figsize=(10, 6))

    plt.barh(
        titles,
        most_rated["rating_count"]
    )

    plt.title("Top 10 Most Rated Movies")

    plt.xlabel("Number of Ratings")

    plt.ylabel("Movie")

    plt.gca().invert_yaxis()

    plt.tight_layout()

    path = os.path.join(
        FIGURES_DIR,
        "most_rated_movies.png"
    )

    plt.savefig(path)

    plt.close()

    return path


# ---------------------------------------------------------
# Main analysis
# ---------------------------------------------------------

if __name__ == "__main__":

    print("=" * 60)
    print("MOVIE RECOMMENDATION SYSTEM - DATA EXPLORATION")
    print("=" * 60)

    # -----------------------------------------------------
    # Load data
    # -----------------------------------------------------

    movies, ratings = load_data()

    # -----------------------------------------------------
    # Basic statistics
    # -----------------------------------------------------

    print("\n" + "-" * 60)
    print("BASIC DATASET STATISTICS")
    print("-" * 60)

    statistics = get_basic_statistics(
        movies,
        ratings
    )

    print(
        f"Number of movies: "
        f"{statistics['number_of_movies']}"
    )

    print(
        f"Number of users: "
        f"{statistics['number_of_users']}"
    )

    print(
        f"Number of ratings: "
        f"{statistics['number_of_ratings']}"
    )

    print(
        f"Average rating: "
        f"{statistics['average_rating']:.2f}"
    )

    print(
        f"Minimum rating: "
        f"{statistics['minimum_rating']}"
    )

    print(
        f"Maximum rating: "
        f"{statistics['maximum_rating']}"
    )

    # -----------------------------------------------------
    # Rating statistics
    # -----------------------------------------------------

    print("\n" + "-" * 60)
    print("RATING STATISTICS")
    print("-" * 60)

    print(
        get_rating_statistics(ratings)
    )

    # -----------------------------------------------------
    # Most rated movies
    # -----------------------------------------------------

    print("\n" + "-" * 60)
    print("TOP 10 MOST RATED MOVIES")
    print("-" * 60)

    most_rated = get_most_rated_movies(
        movies,
        ratings
    )

    print(
        most_rated[
            ["title", "rating_count"]
        ].to_string(index=False)
    )

    # -----------------------------------------------------
    # Highest rated movies
    # -----------------------------------------------------

    print("\n" + "-" * 60)
    print("TOP 10 HIGHEST-RATED MOVIES")
    print("-" * 60)

    highest_rated = get_highest_rated_movies(
        movies,
        ratings
    )

    print(
        highest_rated[
            [
                "title",
                "average_rating",
                "rating_count"
            ]
        ].to_string(index=False)
    )

    # -----------------------------------------------------
    # Genre statistics
    # -----------------------------------------------------

    print("\n" + "-" * 60)
    print("MOVIE GENRE STATISTICS")
    print("-" * 60)

    genre_statistics = get_genre_statistics(
        movies
    )

    print(
        genre_statistics.head(15).to_string(
            index=False
        )
    )

    # -----------------------------------------------------
    # Sparsity
    # -----------------------------------------------------

    print("\n" + "-" * 60)
    print("RATING MATRIX SPARSITY")
    print("-" * 60)

    sparsity = calculate_sparsity(
        movies,
        ratings
    )

    print(
        f"Rating matrix sparsity: "
        f"{sparsity:.2f}%"
    )

    # -----------------------------------------------------
    # Create charts
    # -----------------------------------------------------

    print("\n" + "-" * 60)
    print("CREATING DATA VISUALIZATIONS")
    print("-" * 60)

    rating_chart = plot_rating_distribution(
        ratings
    )

    genre_chart = plot_genre_distribution(
        movies
    )

    popular_chart = plot_most_rated_movies(
        movies,
        ratings
    )

    print(
        f"\nRating distribution chart:"
        f"\n{rating_chart}"
    )

    print(
        f"\nGenre distribution chart:"
        f"\n{genre_chart}"
    )

    print(
        f"\nMost rated movies chart:"
        f"\n{popular_chart}"
    )

    print("\n" + "=" * 60)
    #print("STEP 7 COMPLETED SUCCESSFULLY")
    print("=" * 60)