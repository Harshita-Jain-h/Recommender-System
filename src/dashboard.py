import os
import sys
import pandas as pd


# =========================================================
# MAKE SRC FOLDER AVAILABLE
# =========================================================

SRC_DIR = os.path.dirname(
    os.path.abspath(__file__)
)

if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)


# =========================================================
# IMPORT RECOMMENDATION ENGINE
# =========================================================

from recommender import (
    load_data,
    recommend_for_user,
    get_popular_movies
)


# =========================================================
# LOAD DASHBOARD DATA
# =========================================================

def load_dashboard_data():

    movies, ratings = load_data()

    return movies, ratings


# =========================================================
# GET PERSONALIZED RECOMMENDATIONS
# =========================================================

def get_personalized_recommendations(
    user_id,
    movies,
    ratings,
    prediction_matrix,
    user_ids,
    movie_ids,
    n=10
):

    recommendations = recommend_for_user(
        user_id,
        movies,
        ratings,
        prediction_matrix,
        user_ids,
        movie_ids,
        n
    )

    return recommendations


# =========================================================
# GET POPULAR MOVIES
# =========================================================

def get_dashboard_popular_movies(
    movies,
    ratings,
    n=10
):

    popular_movies = get_popular_movies(
        movies,
        ratings,
        n
    )

    return popular_movies


# =========================================================
# GET MOVIE GENRES
# =========================================================

def get_available_genres(movies):

    genres = set()

    for genre_string in movies["genres"]:

        if pd.isna(genre_string):
            continue

        for genre in genre_string.split("|"):

            if genre != "(no genres listed)":
                genres.add(genre)

    return sorted(genres)


# =========================================================
# FILTER MOVIES BY GENRE
# =========================================================

def get_movies_by_genre(
    movies,
    genre,
    n=10
):

    if genre == "All":

        return movies.head(n)

    filtered_movies = movies[
        movies["genres"].str.contains(
            genre,
            case=False,
            na=False
        )
    ]

    return filtered_movies.head(n)


# =========================================================
# FIND MOVIE BY TITLE
# =========================================================

def search_movies(
    movies,
    search_text,
    n=10
):

    if not search_text:

        return pd.DataFrame()

    search_text = search_text.lower()

    results = movies[
        movies["title"].str.lower().str.contains(
            search_text,
            na=False
        )
    ]

    return results.head(n)


# =========================================================
# DASHBOARD SUMMARY
# =========================================================

def get_dashboard_summary(
    movies,
    ratings
):

    number_of_movies = len(movies)

    number_of_users = ratings[
        "userId"
    ].nunique()

    number_of_ratings = len(ratings)

    average_rating = ratings[
        "rating"
    ].mean()

    return {
        "movies": number_of_movies,
        "users": number_of_users,
        "ratings": number_of_ratings,
        "average_rating": average_rating
    }


# =========================================================
# MAIN TEST
# =========================================================

if __name__ == "__main__":

    print("=" * 60)

    print(
        "STEP 16 - PERSONALIZED RECOMMENDATION DASHBOARD"
    )

    print("=" * 60)

    # -----------------------------------------------------
    # LOAD DATA
    # -----------------------------------------------------

    movies, ratings = load_dashboard_data()

    print()

    print(
        "Movies loaded:",
        len(movies)
    )

    print(
        "Ratings loaded:",
        len(ratings)
    )

    # -----------------------------------------------------
    # DASHBOARD SUMMARY
    # -----------------------------------------------------

    print()

    print("-" * 60)

    print(
        "DASHBOARD SUMMARY"
    )

    print("-" * 60)

    summary = get_dashboard_summary(
        movies,
        ratings
    )

    print(
        "Total movies:",
        summary["movies"]
    )

    print(
        "Total users:",
        summary["users"]
    )

    print(
        "Total ratings:",
        summary["ratings"]
    )

    print(
        "Average rating:",
        round(
            summary["average_rating"],
            2
        )
    )

    # -----------------------------------------------------
    # AVAILABLE GENRES
    # -----------------------------------------------------

    print()

    print("-" * 60)

    print(
        "AVAILABLE GENRES"
    )

    print("-" * 60)

    genres = get_available_genres(
        movies
    )

    print(
        genres
    )

    # -----------------------------------------------------
    # TEST GENRE FILTER
    # -----------------------------------------------------

    print()

    print("-" * 60)

    print(
        "GENRE FILTER TEST"
    )

    print("-" * 60)

    selected_genre = "Action"

    print(
        "Selected genre:",
        selected_genre
    )

    genre_movies = get_movies_by_genre(
        movies,
        selected_genre,
        n=10
    )

    print()

    print(
        genre_movies[
            [
                "movieId",
                "title",
                "genres"
            ]
        ].to_string(
            index=False
        )
    )

    # -----------------------------------------------------
    # TEST MOVIE SEARCH
    # -----------------------------------------------------

    print()

    print("-" * 60)

    print(
        "MOVIE SEARCH TEST"
    )

    print("-" * 60)

    search_text = "Toy Story"

    print(
        "Search:",
        search_text
    )

    search_results = search_movies(
        movies,
        search_text,
        n=10
    )

    print()

    print(
        search_results[
            [
                "movieId",
                "title",
                "genres"
            ]
        ].to_string(
            index=False
        )
    )

    # -----------------------------------------------------
    # POPULAR MOVIES
    # -----------------------------------------------------

    print()

    print("-" * 60)

    print(
        "POPULAR MOVIES"
    )

    print("-" * 60)

    popular_movies = get_dashboard_popular_movies(
        movies,
        ratings,
        n=10
    )

    print()

    print(
        popular_movies[
            [
                "movieId",
                "title",
                "average_rating",
                "rating_count",
                "weighted_rating"
            ]
        ].to_string(
            index=False
        )
    )

    # -----------------------------------------------------
    # COMPLETE
    # -----------------------------------------------------

    print()

    print("=" * 60)

    print(
        "STEP 16 COMPLETED SUCCESSFULLY"
    )

    print("=" * 60)