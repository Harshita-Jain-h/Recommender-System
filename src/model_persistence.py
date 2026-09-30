import os
import joblib

from svd_model import (
    load_training_ratings,
    create_rating_matrix,
    train_svd
)


# ============================================================
# STEP 19 - MODEL PERSISTENCE
# ============================================================


def create_models_directory():
    """
    Create the models directory if it does not already exist.
    """

    models_directory = os.path.join(
        os.path.dirname(os.path.dirname(__file__)),
        "models"
    )

    os.makedirs(
        models_directory,
        exist_ok=True
    )

    return models_directory


def train_and_save_svd_model():
    """
    Train the SVD model and save all required model components.
    """

    print("=" * 60)
    print("STEP 19 - SAVE TRAINED SVD MODEL")
    print("=" * 60)

    # --------------------------------------------------------
    # Load training ratings
    # --------------------------------------------------------

    print("\nLoading training ratings...")

    training_ratings = load_training_ratings()

    print(
        f"Training ratings loaded: "
        f"{len(training_ratings)}"
    )

    # --------------------------------------------------------
    # Create rating matrix
    # --------------------------------------------------------

    print("\nCreating rating matrix...")

    result = create_rating_matrix(
        training_ratings
    )

    rating_matrix = result[0]
    user_ids = result[1]
    movie_ids = result[2]

    print(
        f"Rating matrix shape: "
        f"{rating_matrix.shape}"
    )

    # --------------------------------------------------------
    # Train SVD
    # --------------------------------------------------------

    print("\nTraining SVD model...")

    prediction_matrix, U, sigma, Vt = train_svd(
        rating_matrix,
        50
    )

    print(
        "SVD model training completed."
    )

    print(
        f"Prediction matrix shape: "
        f"{prediction_matrix.shape}"
    )

    # --------------------------------------------------------
    # Create models directory
    # --------------------------------------------------------

    models_directory = create_models_directory()

    print(
        f"\nModel directory:\n"
        f"{models_directory}"
    )

    # --------------------------------------------------------
    # Save prediction matrix
    # --------------------------------------------------------

    joblib.dump(
        prediction_matrix,
        os.path.join(
            models_directory,
            "svd_prediction_matrix.pkl"
        )
    )

    # --------------------------------------------------------
    # Save user IDs
    # --------------------------------------------------------

    joblib.dump(
        user_ids,
        os.path.join(
            models_directory,
            "svd_user_ids.pkl"
        )
    )

    # --------------------------------------------------------
    # Save movie IDs
    # --------------------------------------------------------

    joblib.dump(
        movie_ids,
        os.path.join(
            models_directory,
            "svd_movie_ids.pkl"
        )
    )

    # --------------------------------------------------------
    # Save U matrix
    # --------------------------------------------------------

    joblib.dump(
        U,
        os.path.join(
            models_directory,
            "svd_U.pkl"
        )
    )

    # --------------------------------------------------------
    # Save sigma
    # --------------------------------------------------------

    joblib.dump(
        sigma,
        os.path.join(
            models_directory,
            "svd_sigma.pkl"
        )
    )

    # --------------------------------------------------------
    # Save Vt matrix
    # --------------------------------------------------------

    joblib.dump(
        Vt,
        os.path.join(
            models_directory,
            "svd_Vt.pkl"
        )
    )

    # --------------------------------------------------------
    # Display saved files
    # --------------------------------------------------------

    print("\nSaved model files:")

    model_files = [
        "svd_prediction_matrix.pkl",
        "svd_user_ids.pkl",
        "svd_movie_ids.pkl",
        "svd_U.pkl",
        "svd_sigma.pkl",
        "svd_Vt.pkl"
    ]

    for filename in model_files:
        print(
            f"  [OK] {filename}"
        )

    print("\n" + "=" * 60)
    print(
        "STEP 19 COMPLETED SUCCESSFULLY"
    )
    print("=" * 60)


if __name__ == "__main__":
    train_and_save_svd_model()