import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.sparse.linalg import svds

ratings_df = pd.read_csv('ratings.csv')

ratings_matrix = ratings_df.pivot(index='userId', columns='movieId', values='rating')

print(f"Початковий розмір матриці: {ratings_matrix.shape}")

ratings_matrix = ratings_matrix.dropna(thresh=50, axis=0)

ratings_matrix = ratings_matrix.dropna(thresh=20, axis=1)

print(f"Розмір після фільтрації: {ratings_matrix.shape}")

ratings_matrix_filled = ratings_matrix.fillna(2.5)

R = ratings_matrix_filled.values

user_ratings_mean = np.mean(R, axis=1)

R_demeaned = R - user_ratings_mean.reshape(-1, 1)

U, sigma, Vt = svds(R_demeaned, k=3)

Sigma = np.diag(sigma)

print(f"Розмір U: {U.shape}")
print(f"Розмір Vt: {Vt.shape}")


def plot_3d(matrix, title, num_points=20):
    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(111, projection='3d')
    
    xs = matrix[:num_points, 0]
    ys = matrix[:num_points, 1]
    zs = matrix[:num_points, 2]
    
    ax.scatter(xs, ys, zs, c='b', marker='o')
    
    ax.set_title(title)
        
    plt.show()

plot_3d(U, "User Similarity Space", num_points=20)

plot_3d(Vt.T, "Movie Similarity Space", num_points=20)

# --- PART 2 ---

movies_df = pd.read_csv('movies.csv')

U, sigma, Vt = svds(R_demeaned, k=50)
Sigma = np.diag(sigma)

all_user_predicted_ratings = U @ Sigma @ Vt + user_ratings_mean.reshape(-1, 1)

preds_df = pd.DataFrame(all_user_predicted_ratings, columns=ratings_matrix.columns, index=ratings_matrix.index)

def recommend_movies(user_id, preds_df, movies_df, num_recommendations=10):
    all_predictions = preds_df.loc[user_id]

    watched_movies = ratings_df[ratings_df['userId'] == user_id]['movieId']

    recommendations = all_predictions.drop(index=watched_movies, errors='ignore')

    recommendations = recommendations.sort_values(ascending=False)
    top_recommendations = recommendations.head(num_recommendations)
    
    rec_df = pd.DataFrame(top_recommendations)
    rec_df.columns = ['Predicted Rating']
    
    rec_df = rec_df.merge(movies_df, left_index=True, right_on='movieId')
    
    return rec_df[['movieId', 'title', 'genres', 'Predicted Rating']]

user_id_to_predict = ratings_matrix.index[0]
print(f"Recommendations for User {user_id_to_predict}:")

recs = recommend_movies(user_id_to_predict, preds_df, movies_df, 10)

print(recs)