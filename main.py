import numpy as np

from src.similarity import (
    manual_dot_product,
    manual_cosine_similarity,
    numpy_dot_product,
    numpy_cosine_similarity,
    compare_accuracy,
    compare_execution_speed
)

from src.recommendation import (
    recommend_similar_users,
    recommend_products
)


def main():
    print("=" * 55)
    print("DOT PRODUCT AND COSINE SIMILARITY PROJECT")
    print("=" * 55)

    # Sample vectors
    a = [1, 2, 3, 4, 5]
    b = [2, 3, 4, 5, 6]

    print("\n1. MANUAL IMPLEMENTATION")
    print("Dot Product:", manual_dot_product(a, b))
    print("Cosine Similarity:", manual_cosine_similarity(a, b))

    print("\n2. NUMPY IMPLEMENTATION")
    print("Dot Product:", numpy_dot_product(a, b))
    print("Cosine Similarity:", numpy_cosine_similarity(a, b))

    # Accuracy comparison
    compare_accuracy(a, b)

    # Execution speed comparison
    compare_execution_speed(a, b)

    print("\n3. SIMILAR USER RECOMMENDATION")

    # Rows represent users and columns represent products.
    user_matrix = np.array([
        [5, 4, 0, 0, 3, 0],
        [5, 3, 0, 2, 0, 4],
        [4, 5, 0, 0, 2, 3],
        [0, 0, 5, 4, 3, 0],
        [0, 2, 4, 5, 0, 3]
    ])

    target_user = 0

    similar_users = recommend_similar_users(
        user_matrix, target_user, top_n=3
    )

    print(f"\nUsers similar to User {target_user}:")

    for user_id, score in similar_users:
        print(f"User {user_id}: Dot Product Score = {score}")

    recommendations = recommend_products(
        user_matrix, target_user, top_n=3
    )

    print("\nRecommended Products:")

    if recommendations:
        for product_id, score in recommendations:
            print(
                f"Product {product_id}: Recommendation Score = {score}"
            )
    else:
        print("No new products available.")


if __name__ == "__main__":
    main()
