import os
import sys
import pandas as pd


# =========================================================
# MAKE SRC FOLDER AVAILABLE FOR IMPORTS
# =========================================================

SRC_DIR = os.path.dirname(os.path.abspath(__file__))

if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)


# =========================================================
# IMPORT REQUIRED MODULES
# =========================================================

from svd_model import (
    load_training_ratings,
    create_rating_matrix as create_svd_rating_matrix,
    train_svd
)


# =========================================================
# LOAD MOVIE AND RATING DATA
# =========================================================

def load_data():

    base_dir = os.path.dirname(SRC_DIR)

    movies_path = os.path.join(
        base_dir,
        "data",
        "processed",
        "clean_movies.csv"
    )

    ratings_path = os.path.join(
        base_dir,
        "data",
        "processed",
        "clean_ratings.csv"
    )

    movies = pd.read_csv(movies_path)
    ratings = pd.read_csv(ratings_path)

    return movies, ratings


# =========================================================
# CHECK WHETHER USER EXISTS
# =========================================================

def user_exists(user_id, ratings):

    return user_id in ratings["userId"].values


# =========================================================
# GET MOVIES ALREADY RATED BY USER
# =========================================================

def get_rated_movies(user_id, ratings):

    user_ratings = ratings[
        ratings["userId"] == user_id
    ]

    return set(
        user_ratings["movieId"].values
    )


# =========================================================
# POPULAR MOVIE RECOMMENDATIONS
# COLD-START STRATEGY FOR NEW USERS
# =========================================================

def get_popular_movies(
    movies,
    ratings,
    n=10
):

    movie_stats = ratings.groupby(
        "movieId"
    ).agg(
        rating_count=("rating", "count"),
        average_rating=("rating", "mean")
    ).reset_index()

    # Overall average rating
    global_average = ratings["rating"].mean()

    # Minimum number of ratings required
    minimum_ratings = 50

    # Weighted rating formula
    movie_stats["weighted_rating"] = (
        (
            movie_stats["rating_count"]
            /
            (
                movie_stats["rating_count"]
                + minimum_ratings
            )
        )
        *
        movie_stats["average_rating"]
        +
        (
            minimum_ratings
            /
            (
                movie_stats["rating_count"]
                + minimum_ratings
            )
        )
        *
        global_average
    )

    # Sort by weighted rating
    popular = movie_stats.sort_values(
        "weighted_rating",
        ascending=False
    ).head(n)

    # Add movie information
    result = popular.merge(
        movies,
        on="movieId",
        how="left"
    )

    return result[
        [
            "movieId",
            "title",
            "genres",
            "average_rating",
            "rating_count",
            "weighted_rating"
        ]
    ]


# =========================================================
# PERSONALIZED SVD RECOMMENDATIONS
# FOR EXISTING USERS
# =========================================================

def get_svd_recommendations_for_user(
    user_id,
    movies,
    ratings,
    prediction_matrix,
    user_ids,
    movie_ids,
    n=10
):

    # Check if user exists in SVD training data
    if user_id not in user_ids:

        return pd.DataFrame()

    # Convert IDs to normal Python lists
    user_id_list = list(user_ids)
    movie_id_list = list(movie_ids)

    # Find user's row
    user_index = user_id_list.index(
        user_id
    )

    # Get predicted ratings for this user
    predicted_ratings = prediction_matrix[
        user_index
    ]

    # Get movies already rated by user
    rated_movies = get_rated_movies(
        user_id,
        ratings
    )

    recommendations = []

    # Go through every movie
    for movie_index, movie_id in enumerate(
        movie_id_list
    ):

        # Do not recommend already-rated movies
        if movie_id in rated_movies:
            continue

        predicted_rating = predicted_ratings[
            movie_index
        ]

        recommendations.append(
            (
                movie_id,
                predicted_rating
            )
        )

    # Sort by predicted rating
    recommendations.sort(
        key=lambda x: x[1],
        reverse=True
    )

    # Select top N
    recommendations = recommendations[
        :n
    ]

    # Convert to DataFrame
    result = pd.DataFrame(
        recommendations,
        columns=[
            "movieId",
            "predicted_rating"
        ]
    )

    # Add movie details
    result = result.merge(
        movies,
        on="movieId",
        how="left"
    )

    return result[
        [
            "movieId",
            "title",
            "genres",
            "predicted_rating"
        ]
    ]


# =========================================================
# MAIN RECOMMENDATION ENGINE
# =========================================================

def recommend_for_user(
    user_id,
    movies,
    ratings,
    prediction_matrix,
    user_ids,
    movie_ids,
    n=10
):

    # -----------------------------------------------------
    # NEW USER
    # -----------------------------------------------------

    if not user_exists(
        user_id,
        ratings
    ):

        print(
            "NEW USER DETECTED"
        )

        print(
            "Using popular-movie cold-start recommendations."
        )

        recommendations = get_popular_movies(
            movies,
            ratings,
            n
        )

        return recommendations

    # -----------------------------------------------------
    # EXISTING USER
    # -----------------------------------------------------

    print(
        "EXISTING USER DETECTED"
    )

    print(
        "Using SVD-based personalized recommendations."
    )

    recommendations = get_svd_recommendations_for_user(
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
# MAIN TEST
# =========================================================

if __name__ == "__main__":

    print("=" * 60)

    print(
        "STEP 15 - UNIFIED RECOMMENDATION ENGINE"
    )

    print("=" * 60)

    # -----------------------------------------------------
    # LOAD DATA
    # -----------------------------------------------------

    movies, ratings = load_data()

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
    # PREPARE SVD MODEL
    # -----------------------------------------------------

    print()

    print(
        "Preparing SVD recommendation model..."
    )

    # Load training ratings
    training_ratings = load_training_ratings()

    print(
        "Training ratings loaded:",
        len(training_ratings)
    )

    # Create rating matrix
    svd_result = create_svd_rating_matrix(
        training_ratings
    )

    # The function returns:
    #
    # rating_matrix
    # user_ids
    # movie_ids

    svd_rating_matrix = svd_result[0]

    user_ids = svd_result[1]

    movie_ids = svd_result[2]

    print(
        "Rating matrix shape:",
        svd_rating_matrix.shape
    )

    # -----------------------------------------------------
    # TRAIN SVD
    # -----------------------------------------------------

    prediction_matrix, U, sigma, Vt = train_svd(
        svd_rating_matrix,
        50
    )

    print(
        "SVD model ready."
    )

    print(
        "Prediction matrix shape:",
        prediction_matrix.shape
    )

    print(
        "Number of users:",
        len(user_ids)
    )

    print(
        "Number of movies:",
        len(movie_ids)
    )

    # -----------------------------------------------------
    # TEST 1: EXISTING USER
    # -----------------------------------------------------

    existing_user_id = 1

    print()

    print("-" * 60)

    print(
        "TEST 1: EXISTING USER"
    )

    print("-" * 60)

    print(
        "User ID:",
        existing_user_id
    )

    existing_recommendations = recommend_for_user(
        existing_user_id,
        movies,
        ratings,
        prediction_matrix,
        user_ids,
        movie_ids,
        n=10
    )

    print()

    print(
        "Recommendations for existing user:"
    )

    print(
        existing_recommendations.to_string(
            index=False
        )
    )

    # -----------------------------------------------------
    # TEST 2: NEW USER
    # -----------------------------------------------------

    new_user_id = 9999

    print()

    print("-" * 60)

    print(
        "TEST 2: NEW USER"
    )

    print("-" * 60)

    print(
        "User ID:",
        new_user_id
    )

    new_user_recommendations = recommend_for_user(
        new_user_id,
        movies,
        ratings,
        prediction_matrix,
        user_ids,
        movie_ids,
        n=10
    )

    print()

    print(
        "Recommendations for new user:"
    )

    print(
        new_user_recommendations.to_string(
            index=False
        )
    )

    # -----------------------------------------------------
    # STEP 15 COMPLETE
    # -----------------------------------------------------

    print()

    print("=" * 60)

    print(
        "STEP 15 COMPLETED SUCCESSFULLY"
    )

    print("=" * 60)