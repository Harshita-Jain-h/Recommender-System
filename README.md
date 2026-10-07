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
- 🎬 Movie Recommendation
- 👤 User-Based Recommendations
- 🎭 Content-Based Filtering
- 👥 Collaborative Filtering
- 🧠 SVD-Based Recommendation
- 📊 RMSE and MAE Evaluation
- ❄️ Cold-Start Handling
- 📈 Recommendation Analysis
- 🌐 Interactive Streamlit Dashboard
- 📚 MovieLens Dataset Support

## 🛠️ Technologies Used
- Python
- Pandas
- NumPy
- Scikit-learn
- SciPy
- Streamlit
- Matplotlib
- Seaborn
- Pickle
- Machine Learning

## 📊 Dataset

The project uses the MovieLens ml-latest-small dataset.

Dataset information:

Movies       : 9,742
Users        : 610
Ratings      : 100,836
Average Rating: 3.50

The dataset contains movie information, genres, users, and ratings.

## 🧠 Recommendation Techniques
## 1. Content-Based Filtering

Content-based filtering recommends movies based on their characteristics such as:

- Movie genres
- Movie similarity
Previously preferred content
## 2. Collaborative Filtering

Collaborative filtering uses user-rating information to identify similarities between users and movies.

## 3. SVD

Singular Value Decomposition (SVD) is used to decompose the user-item rating matrix and predict missing movie ratings.

## 📦 Installation

Create a virtual environment:

- python -m venv .venv

Activate it on Windows:

- .venv\Scripts\activate

Install dependencies:

- pip install -r requirements.txt

## ▶️ How to Run

Open the project folder in VS Code and run:

- streamlit run app/app.py

The application will be available at:localHost

## 📈 Model Evaluation

The recommendation models are evaluated using metrics such as:

- RMSE (Root Mean Squared Error)
- MAE (Mean Absolute Error)

These metrics help determine how accurately the system predicts user ratings.

## 📂 Project Structure
```text
RecommendationSystem/
│
├── app/
│   └── app.py
│
├── data/
│   ├── movies.csv
│   ├── ratings.csv
│   ├── clean_movies.csv
│   ├── clean_ratings.csv
│   ├── train_ratings.csv
│   └── test_ratings.csv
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
│
├── src/
│
├── requirements.txt
├── README.md
└── .gitignore
```

## 🎯 Project Objective

The objective of this project is to build an intelligent movie recommendation system capable of recommending movies to users based on their preferences and historical rating information.

## 🚀 Future Improvements
- 🤖 Deep Learning Recommendation Models
- 🎬 Larger Movie Dataset
- 👤 Personalized User Profiles
- ⭐ Real-Time Rating Updates
- 🧠 Neural Collaborative Filtering
- ☁️ Cloud Deployment
- 📱 Mobile Application

## 👨‍💻 Author
- Harshita Jain
