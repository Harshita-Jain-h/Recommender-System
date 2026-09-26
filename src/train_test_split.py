"""
Train/Test Data Preparation Module
-----------------------------------

This module prepares the MovieLens ratings data
for machine learning and recommendation model evaluation.

The ratings are divided into:

    Training data -> 80%
    Testing data  -> 20%

The training data is used to build recommendation models.

The testing data is used to evaluate model performance
using metrics such as RMSE and MAE.
"""

import os
import pandas as pd

from sklearn.model_selection import train_test_split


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

RATINGS_PATH = os.path.join(
    PROCESSED_DIR,
    "clean_ratings.csv"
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
# Load cleaned ratings
# ---------------------------------------------------------

def load_clean_ratings():
    """
    Load the cleaned ratings dataset.

    Returns:
        pandas DataFrame
    """

    if not os.path.exists(RATINGS_PATH):
        raise FileNotFoundError(
            f"Clean ratings file not found at:\n{RATINGS_PATH}\n\n"
            "Please complete Step 6 first."
        )

    ratings = pd.read_csv(RATINGS_PATH)

    return ratings


# ---------------------------------------------------------
# Create train/test split
# ---------------------------------------------------------

def create_train_test_split(
    ratings,
    test_size=0.20,
    random_state=42
):
    """
    Split ratings into training and testing datasets.

    Args:
        ratings: Clean ratings DataFrame.
        test_size: Percentage of data used for testing.
        random_state: Seed for reproducible splitting.

    Returns:
        train_ratings
        test_ratings
    """

    train_ratings, test_ratings = train_test_split(
        ratings,
        test_size=test_size,
        random_state=random_state
    )

    # Reset indexes after splitting.
    train_ratings = train_ratings.reset_index(
        drop=True
    )

    test_ratings = test_ratings.reset_index(
        drop=True
    )

    return train_ratings, test_ratings


# ---------------------------------------------------------
# Validate train/test data
# ---------------------------------------------------------

def validate_split(train_ratings, test_ratings):
    """
    Perform basic validation on the train/test datasets.
    """

    # Check that neither dataset is empty.
    if len(train_ratings) == 0:
        raise ValueError(
            "Training dataset is empty."
        )

    if len(test_ratings) == 0:
        raise ValueError(
            "Testing dataset is empty."
        )

    # Check that all required columns exist.
    required_columns = {
        "userId",
        "movieId",
        "rating"
    }

    if not required_columns.issubset(
        train_ratings.columns
    ):
        raise ValueError(
            "Required columns missing from training data."
        )

    if not required_columns.issubset(
        test_ratings.columns
    ):
        raise ValueError(
            "Required columns missing from testing data."
        )

    return True


# ---------------------------------------------------------
# Save train/test data
# ---------------------------------------------------------

def save_train_test_data(
    train_ratings,
    test_ratings
):
    """
    Save training and testing datasets.
    """

    os.makedirs(
        PROCESSED_DIR,
        exist_ok=True
    )

    train_ratings.to_csv(
        TRAIN_PATH,
        index=False
    )

    test_ratings.to_csv(
        TEST_PATH,
        index=False
    )

    return TRAIN_PATH, TEST_PATH


# ---------------------------------------------------------
# Main test
# ---------------------------------------------------------

if __name__ == "__main__":

    print("=" * 60)
    print("MOVIE RECOMMENDATION SYSTEM")
    print("TRAIN / TEST DATA PREPARATION")
    print("=" * 60)

    # -----------------------------------------------------
    # Load cleaned ratings
    # -----------------------------------------------------

    print("\nLoading cleaned ratings...")

    ratings = load_clean_ratings()

    print(
        f"Total ratings loaded: {len(ratings)}"
    )

    # -----------------------------------------------------
    # Create split
    # -----------------------------------------------------

    print("\n" + "-" * 60)
    print("CREATING TRAIN / TEST SPLIT")
    print("-" * 60)

    train_ratings, test_ratings = (
        create_train_test_split(
            ratings,
            test_size=0.20,
            random_state=42
        )
    )

    # -----------------------------------------------------
    # Validate
    # -----------------------------------------------------

    validate_split(
        train_ratings,
        test_ratings
    )

    # -----------------------------------------------------
    # Display results
    # -----------------------------------------------------

    print(
        f"\nTraining ratings: "
        f"{len(train_ratings)}"
    )

    print(
        f"Testing ratings: "
        f"{len(test_ratings)}"
    )

    print(
        f"\nTraining percentage: "
        f"{len(train_ratings) / len(ratings) * 100:.2f}%"
    )

    print(
        f"Testing percentage: "
        f"{len(test_ratings) / len(ratings) * 100:.2f}%"
    )

    # -----------------------------------------------------
    # Check users and movies
    # -----------------------------------------------------

    print("\n" + "-" * 60)
    print("TRAINING DATA INFORMATION")
    print("-" * 60)

    print(
        f"Unique users: "
        f"{train_ratings['userId'].nunique()}"
    )

    print(
        f"Unique movies: "
        f"{train_ratings['movieId'].nunique()}"
    )

    print("\n" + "-" * 60)
    print("TESTING DATA INFORMATION")
    print("-" * 60)

    print(
        f"Unique users: "
        f"{test_ratings['userId'].nunique()}"
    )

    print(
        f"Unique movies: "
        f"{test_ratings['movieId'].nunique()}"
    )

    # -----------------------------------------------------
    # Rating range
    # -----------------------------------------------------

    print("\n" + "-" * 60)
    print("RATING RANGE")
    print("-" * 60)

    print(
        f"Training minimum rating: "
        f"{train_ratings['rating'].min()}"
    )

    print(
        f"Training maximum rating: "
        f"{train_ratings['rating'].max()}"
    )

    print(
        f"Testing minimum rating: "
        f"{test_ratings['rating'].min()}"
    )

    print(
        f"Testing maximum rating: "
        f"{test_ratings['rating'].max()}"
    )

    # -----------------------------------------------------
    # Save datasets
    # -----------------------------------------------------

    print("\n" + "-" * 60)
    print("SAVING TRAIN / TEST DATA")
    print("-" * 60)

    train_path, test_path = save_train_test_data(
        train_ratings,
        test_ratings
    )

    print(
        f"\nTraining data saved to:\n{train_path}"
    )

    print(
        f"\nTesting data saved to:\n{test_path}"
    )

    # -----------------------------------------------------
    # Display sample
    # -----------------------------------------------------

    print("\n" + "-" * 60)
    print("TRAINING DATA SAMPLE")
    print("-" * 60)

    print(
        train_ratings.head().to_string(
            index=False
        )
    )

    print("\n" + "-" * 60)
    print("TESTING DATA SAMPLE")
    print("-" * 60)

    print(
        test_ratings.head().to_string(
            index=False
        )
    )

    print("\n" + "=" * 60)
    #print("STEP 8 COMPLETED SUCCESSFULLY")
    print("=" * 60)