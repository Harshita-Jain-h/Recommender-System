# 🎬 Movie Recommendation System

A Machine Learning based Movie Recommendation System built using Python. This project provides personalized movie recommendations using Content-Based Filtering, Collaborative Filtering, and SVD Matrix Factorization.

## 📌 Project Overview

The Movie Recommendation System is designed to recommend movies to users based on their interests and previous ratings.

The project uses the MovieLens dataset and implements multiple recommendation techniques:

- Content-Based Filtering
- Collaborative Filtering
- SVD Matrix Factorization
- RMSE and MAE Evaluation
- Cold-Start Handling
- Model Persistence
- Interactive Streamlit Dashboard

## ✨ Features

### 1. Content-Based Filtering

Recommends movies based on their characteristics and genres.

The system uses TF-IDF Vectorization to convert movie information into numerical feature vectors and calculates similarity between movies.

### 2. Collaborative Filtering

Recommends movies based on the rating behavior of similar users.

The system analyzes:

- User ratings
- Similar users
- Rating patterns
- Movies preferred by similar users

### 3. SVD Matrix Factorization

The system uses Singular Value Decomposition (SVD) to learn hidden relationships between users and movies.

The rating matrix is approximately represented as:

R ≈ U × Σ × Vᵀ

Where:

- R = User-Movie Rating Matrix
- U = User Latent Feature Matrix
- Σ = Singular Value Matrix
- Vᵀ = Movie Latent Feature Matrix

### 4. Cold-Start Handling

The project handles situations where limited information is available.

**New User:** Popular movies can be recommended when a user has no previous ratings.

**Existing User:** Personalized recommendations can be generated using the user's rating history.

**New Movie:** Content-based information can help recommend movies with limited rating information.

### 5. Model Evaluation

The system evaluates prediction performance using:

- RMSE
- MAE

Lower values indicate smaller prediction errors on the evaluated test data.

### 6. Model Persistence

Trained model components are saved so that the recommendation system can reuse them without retraining every time.

The project stores:

- SVD prediction matrix
- User IDs
- Movie IDs
- SVD U matrix
- SVD Sigma matrix
- SVD Vᵀ matrix

### 7. Streamlit Dashboard

The project includes an interactive web application developed using Streamlit.

Users can interact with the recommendation system through a simple graphical interface.

## 🛠️ Technologies Used

| Technology | Purpose |
|------------|---------|
| Python | Programming Language |
| Pandas | Data Processing |
| NumPy | Numerical Computation |
| Scikit-learn | Machine Learning |
| SciPy | Matrix Operations |
| Streamlit | Web Application |
| Jupyter Notebook | Data Analysis |
| Pickle | Model Persistence |
| MovieLens | Dataset |

## 📂 Project Structure

```text
RecommendationSystem/
│
├── app/
│   └── app.py
│
├── data/
│   ├── raw/
│   │   └── ml-latest-small/
│   │       ├── movies.csv
│   │       ├── ratings.csv
│   │       ├── links.csv
│   │       └── tags.csv
│   │
│   └── processed/
│       ├── clean_movies.csv
│       ├── clean_ratings.csv
│       ├── train_ratings.csv
│       └── test_ratings.csv
│
├── models/
│   ├── svd_prediction_matrix.pkl
│   ├── svd_user_ids.pkl
│   ├── svd_movie_ids.pkl
│   ├── svd_U.pkl
│   ├── svd_sigma.pkl
│   └── svd_Vt.pkl
│
├── notebooks/
│   └── recommendation_analysis.ipynb
│
├── src/
│   ├── content_based.py
│   ├── collaborative.py
│   ├── data_loader.py
│   ├── preprocessing.py
│   ├── data_exploration.py
│   ├── train_test_split.py
│   ├── svd_model.py
│   ├── evaluation.py
│   ├── cold_start.py
│   ├── recommender.py
│   └── model_persistence.py
│
├── train.py
├── requirements.txt
├── README.md
└── .gitignore