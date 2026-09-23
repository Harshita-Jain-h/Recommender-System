"""
train.py

Main training entry point for the Movie Recommendation System.

This script trains the SVD recommendation model and
saves the trained model components inside the models/ directory.
"""

import os
import sys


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

if SRC_PATH not in sys.path:
    sys.path.insert(
        0,
        SRC_PATH
    )


# ============================================================
# IMPORT MODEL TRAINING FUNCTION
# ============================================================

from model_persistence import train_and_save_svd_model


# ============================================================
# MAIN FUNCTION
# ============================================================

def main():
    """
    Start the SVD model training process.
    """

    print("=" * 60)
    print("MOVIE RECOMMENDATION SYSTEM")
    print("MODEL TRAINING")
    print("=" * 60)

    print()
    print("Starting SVD model training...")
    print()

    train_and_save_svd_model()

    print()
    print("=" * 60)
    print("TRAINING ENTRY POINT COMPLETED SUCCESSFULLY")
    print("=" * 60)


# ============================================================
# PROGRAM ENTRY POINT
# ============================================================

if __name__ == "__main__":
    main()