import numpy as np
from src.similarity import manual_dot_product


def recommend_similar_users(user_matrix, target_user, top_n=3):
    """
    Find similar users using manual dot products.
    Each row represents a user's product ratings.
    """

    target_vector = user_matrix[target_user]
    similarities = []

    for user_id in range(len(user_matrix)):
        if user_id == target_user:
            continue

        score = manual_dot_product(
            target_vector,
            user_matrix[user_id]
        )

        similarities.append((user_id, score))

    similarities.sort(key=lambda item: item[1], reverse=True)

    return similarities[:top_n]


def recommend_products(user_matrix, target_user, top_n=3):
    """
    Recommend products based on similar users'
    ratings using dot-product scores.
    """

    similar_users = recommend_similar_users(
        user_matrix, target_user
    )

    target_vector = user_matrix[target_user]
    product_scores = {}

    for user_id, similarity in similar_users:
        if similarity <= 0:
            continue

        for product_id, rating in enumerate(user_matrix[user_id]):
            if target_vector[product_id] == 0 and rating > 0:
                product_scores[product_id] = (
                    product_scores.get(product_id, 0)
                    + similarity * rating
                )

    recommendations = sorted(
        product_scores.items(),
        key=lambda item: item[1],
        reverse=True
    )

    return recommendations[:top_n]
