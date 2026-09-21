# Movie Recommendation System

A Python-based Movie Recommendation System built using the MovieLens dataset.

The system combines content-based filtering, collaborative filtering, and
matrix factorization using Singular Value Decomposition (SVD) to generate
personalized movie recommendations.

A Streamlit-based dashboard provides an interactive user interface for
searching movies, exploring genres, viewing popular movies, and generating
personalized recommendations.

---

## 1. Project Overview

The Movie Recommendation System is designed to recommend movies to users
based on movie characteristics and user-rating behavior.

The system implements three major recommendation approaches:

1. Content-Based Filtering
2. Collaborative Filtering
3. Matrix Factorization using SVD

The system also includes:

- Data preprocessing
- Exploratory data analysis
- Train-test splitting
- RMSE and MAE evaluation
- Cold-start handling
- Model persistence
- Personalized recommendations
- Interactive Streamlit dashboard

---

## 2. Objectives

The main objectives of the project are:

- To develop a complete movie recommendation system.
- To preprocess and analyze movie-rating data.
- To implement content-based filtering using TF-IDF.
- To implement collaborative filtering using user similarity.
- To implement matrix factorization using SVD.
- To evaluate recommendation performance using RMSE and MAE.
- To handle new users and new movies using cold-start strategies.
- To save trained models for reuse.
- To provide an interactive web-based recommendation dashboard.

---

## 3. Dataset

The project uses the MovieLens Latest Small dataset.

The dataset contains:

- 9,742 movies
- 610 users
- 100,836 ratings

### Dataset files

```text
movies.csv
ratings.csv