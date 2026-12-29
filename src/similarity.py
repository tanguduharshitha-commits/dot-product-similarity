import numpy as np
import timeit


def manual_dot_product(a, b):
    """Calculate dot product using pure Python loops."""
    if len(a) != len(b):
        raise ValueError("Vectors must have equal length")

    result = 0
    for i in range(len(a)):
        result += a[i] * b[i]

    return result


def manual_magnitude(vector):
    """Calculate vector magnitude using pure Python."""
    total = 0
    for value in vector:
        total += value * value

    return total ** 0.5


def manual_cosine_similarity(a, b):
    """Calculate cosine similarity using pure Python."""
    dot = manual_dot_product(a, b)
    mag_a = manual_magnitude(a)
    mag_b = manual_magnitude(b)

    if mag_a == 0 or mag_b == 0:
        return 0.0

    return dot / (mag_a * mag_b)


def numpy_dot_product(a, b):
    """Calculate dot product using NumPy."""
    return float(np.dot(a, b))


def numpy_cosine_similarity(a, b):
    """Calculate cosine similarity using NumPy."""
    dot = np.dot(a, b)
    denominator = np.linalg.norm(a) * np.linalg.norm(b)

    if denominator == 0:
        return 0.0

    return float(dot / denominator)


def compare_execution_speed(a, b, repetitions=10000):
    """Compare manual and NumPy execution times."""

    manual_dot_time = timeit.timeit(
        lambda: manual_dot_product(a, b),
        number=repetitions
    )

    numpy_dot_time = timeit.timeit(
        lambda: numpy_dot_product(a, b),
        number=repetitions
    )

    manual_cosine_time = timeit.timeit(
        lambda: manual_cosine_similarity(a, b),
        number=repetitions
    )

    numpy_cosine_time = timeit.timeit(
        lambda: numpy_cosine_similarity(a, b),
        number=repetitions
    )

    print("\nEXECUTION SPEED COMPARISON")
    print("-" * 45)
    print(f"Manual Dot Product: {manual_dot_time:.6f} seconds")
    print(f"NumPy Dot Product:  {numpy_dot_time:.6f} seconds")
    print(f"Manual Cosine:      {manual_cosine_time:.6f} seconds")
    print(f"NumPy Cosine:       {numpy_cosine_time:.6f} seconds")


def compare_accuracy(a, b):
    """Compare mathematical outputs of both implementations."""

    manual_dot = manual_dot_product(a, b)
    numpy_dot = numpy_dot_product(a, b)

    manual_cosine = manual_cosine_similarity(a, b)
    numpy_cosine = numpy_cosine_similarity(a, b)

    print("\nACCURACY COMPARISON")
    print("-" * 45)
    print(f"Manual Dot Product: {manual_dot:.6f}")
    print(f"NumPy Dot Product:  {numpy_dot:.6f}")
    print(f"Dot Difference:     {abs(manual_dot - numpy_dot):.10f}")

    print(f"Manual Cosine:      {manual_cosine:.6f}")
    print(f"NumPy Cosine:       {numpy_cosine:.6f}")
    print(f"Cosine Difference:  {abs(manual_cosine - numpy_cosine):.10f}")

    print(
        "Results match:",
        np.isclose(manual_dot, numpy_dot)
        and np.isclose(manual_cosine, numpy_cosine)
    )
