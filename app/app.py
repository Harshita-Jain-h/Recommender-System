import os
import sys

import joblib
import pandas as pd
import streamlit as st


# ============================================================
# PROJECT PATH CONFIGURATION
# ============================================================

PROJECT_ROOT = os.path.dirname(
    os.path.dirname(
        os.path.abspath(__file__)
    )
)

SRC_PATH = os.path.join(
    PROJECT_ROOT,
    "src"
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
    get_popular_movies,
    recommend_for_user
)

from dashboard import (
    get_available_genres,
    get_movies_by_genre,
    search_movies,
    get_dashboard_summary
)


# ============================================================
# STREAMLIT PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Movie Recommendation System",
    page_icon="🎬",
    layout="wide"
)


# ============================================================
# CUSTOM CSS
# ============================================================

st.markdown(
    """
    <style>

    .main-title {
        font-size: 38px;
        font-weight: bold;
        margin-bottom: 5px;
    }

    .subtitle {
        font-size: 18px;
        color: #666666;
        margin-bottom: 25px;
    }

    .section-title {
        font-size: 25px;
        font-weight: bold;
        margin-top: 20px;
        margin-bottom: 10px;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# ============================================================
# LOAD MOVIE AND RATING DATA
# ============================================================

@st.cache_data
def load_movie_data():

    movies, ratings = load_data()

    return movies, ratings


movies, ratings = load_movie_data()


# ============================================================
# LOAD SAVED SVD MODEL
# ============================================================

@st.cache_resource
def load_saved_svd_model():

    models_directory = os.path.join(
        PROJECT_ROOT,
        "models"
    )

    prediction_path = os.path.join(
        models_directory,
        "svd_prediction_matrix.pkl"
    )

    user_ids_path = os.path.join(
        models_directory,
        "svd_user_ids.pkl"
    )

    movie_ids_path = os.path.join(
        models_directory,
        "svd_movie_ids.pkl"
    )

    required_files = [
        prediction_path,
        user_ids_path,
        movie_ids_path
    ]

    for file_path in required_files:

        if not os.path.exists(file_path):

            raise FileNotFoundError(
                f"Required model file not found:\n"
                f"{file_path}\n\n"
                f"Please run:\n"
                f"python src\\model_persistence.py"
            )

    prediction_matrix = joblib.load(
        prediction_path
    )

    user_ids = joblib.load(
        user_ids_path
    )

    movie_ids = joblib.load(
        movie_ids_path
    )

    return (
        prediction_matrix,
        user_ids,
        movie_ids
    )


# ============================================================
# APPLICATION HEADER
# ============================================================

st.markdown(
    '<div class="main-title">🎬 Movie Recommendation System</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Content-Based Filtering • Collaborative Filtering • SVD • Cold Start'
    '</div>',
    unsafe_allow_html=True
)


# ============================================================
# DATASET SUMMARY
# ============================================================

number_of_movies = len(movies)

number_of_users = ratings["userId"].nunique()

number_of_ratings = len(ratings)

average_rating = ratings["rating"].mean()


col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric(
        "Movies",
        number_of_movies
    )

with col2:
    st.metric(
        "Users",
        number_of_users
    )

with col3:
    st.metric(
        "Ratings",
        number_of_ratings
    )

with col4:
    st.metric(
        "Average Rating",
        f"{average_rating:.2f}"
    )


# ============================================================
# SIDEBAR
# ============================================================

st.sidebar.header(
    "Recommendation Settings"
)

user_id = st.sidebar.number_input(
    "Enter User ID",
    min_value=1,
    value=1,
    step=1
)

number_of_recommendations = st.sidebar.slider(
    "Number of Recommendations",
    min_value=5,
    max_value=20,
    value=10
)

generate_button = st.sidebar.button(
    "Generate Recommendations"
)


# ============================================================
# PERSONALIZED RECOMMENDATIONS
# ============================================================

if generate_button:

    try:

        with st.spinner(
            "Loading recommendation model..."
        ):

            prediction_matrix, user_ids, movie_ids = (
                load_saved_svd_model()
            )

        st.success(
            "Saved SVD model loaded successfully."
        )

        recommendations = recommend_for_user(
            int(user_id),
            movies,
            ratings,
            prediction_matrix,
            user_ids,
            movie_ids,
            number_of_recommendations
        )

        st.markdown(
            '<div class="section-title">'
            '🎯 Personalized Recommendations'
            '</div>',
            unsafe_allow_html=True
        )

        if int(user_id) in set(user_ids):

            st.info(
                "Existing user detected. "
                "SVD-based personalized recommendations are being used."
            )

        else:

            st.info(
                "New user detected. "
                "Cold-start popular-movie recommendations are being used."
            )

        if recommendations is not None and len(
            recommendations
        ) > 0:

            display_recommendations = recommendations.copy()

            if "predicted_rating" in display_recommendations.columns:

                display_recommendations[
                    "predicted_rating"
                ] = display_recommendations[
                    "predicted_rating"
                ].round(2)

            if "weighted_rating" in display_recommendations.columns:

                display_recommendations[
                    "weighted_rating"
                ] = display_recommendations[
                    "weighted_rating"
                ].round(2)

            st.dataframe(
                display_recommendations,
                width="stretch",
                hide_index=True
            )

        else:

            st.warning(
                "No recommendations were generated."
            )

    except Exception as error:

        st.error(
            "An error occurred while generating recommendations."
        )

        st.exception(error)


# ============================================================
# POPULAR MOVIES
# ============================================================

st.markdown(
    '<div class="section-title">'
    '🔥 Popular Movies'
    '</div>',
    unsafe_allow_html=True
)

popular_movies = get_popular_movies(
    movies,
    ratings,
    10
)

if popular_movies is not None:

    popular_display = popular_movies.copy()

    if "average_rating" in popular_display.columns:

        popular_display[
            "average_rating"
        ] = popular_display[
            "average_rating"
        ].round(2)

    if "weighted_rating" in popular_display.columns:

        popular_display[
            "weighted_rating"
        ] = popular_display[
            "weighted_rating"
        ].round(2)

    st.dataframe(
        popular_display,
        width="stretch",
        hide_index=True
    )


# ============================================================
# MOVIE SEARCH
# ============================================================

st.markdown(
    '<div class="section-title">'
    '🔎 Search Movies'
    '</div>',
    unsafe_allow_html=True
)

search_query = st.text_input(
    "Enter a movie title"
)

if search_query.strip():

    search_results = search_movies(
        movies,
        search_query
    )

    if len(search_results) > 0:

        st.dataframe(
            search_results,
            width="stretch",
            hide_index=True
        )

    else:

        st.warning(
            "No matching movies found."
        )


# ============================================================
# GENRE EXPLORER
# ============================================================

st.markdown(
    '<div class="section-title">'
    '🎭 Explore by Genre'
    '</div>',
    unsafe_allow_html=True
)

genres = get_available_genres(
    movies
)

selected_genre = st.selectbox(
    "Select a genre",
    ["Select a genre"] + genres
)

if selected_genre != "Select a genre":

    genre_movies = get_movies_by_genre(
        movies,
        selected_genre
    )

    st.dataframe(
        genre_movies,
        width="stretch",
        hide_index=True
    )


# ============================================================
# FOOTER
# ============================================================

st.markdown("---")

st.caption(
    "Movie Recommendation System | "
    "MovieLens Dataset | "
    "Content-Based + Collaborative Filtering + SVD"
)