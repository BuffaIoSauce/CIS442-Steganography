from pathlib import Path
import csv
import numpy as np

from sequential_lsb import embed_sequential, extract_sequential
from password_lsb import embed_password, extract_password
from image_analysis import generate_histogram, chi_square_test, measure_distortion


def batch_experiment(cover_folder, sequential_folder, password_folder):
    cover_folder = Path(cover_folder)
    sequential_folder = Path(sequential_folder)
    password_folder = Path(password_folder)
    sequential_folder.mkdir(parents=True, exist_ok=True)
    password_folder.mkdir(parents=True, exist_ok=True)

    cover_images = sorted(cover_folder.glob("*.png"))
    if len(cover_images) != 50:
        raise ValueError("Batch experiments require 50 PNG covers")

    embedding_rates = [0.10, 0.50, 0.90]
    password = "Forensics123"
    rng = np.random.default_rng(42)
    experiment_records = []
    histogram_records = []

    print("Cover images found:", len(cover_images))
    print("Total experiments:", len(cover_images) * len(embedding_rates) * 2)

    for index, image in enumerate(cover_images, start=1):
        # Each histogram count represents one RGB channel and one available bit.
        original_histogram = generate_histogram(image)
        capacity_bits = int(original_histogram.sum())
        original_chi_square, original_p_value = chi_square_test(original_histogram)

        experiment_records.append([
            image.name, image.name, "Original", 0, capacity_bits,
            0, 0, "N/A", original_chi_square, original_p_value,
            original_chi_square / capacity_bits, 0, 0, 0, 0
        ])
        histogram_records.append([
            image.name, image.name, "Original", 0, *original_histogram.tolist()
        ])


        for embedding_rate in embedding_rates:
            message_length = int(capacity_bits * embedding_rate) // 8
            payload_bits = message_length * 8
            rate_label = int(embedding_rate * 100)

            # Both methods receive the same payload for this cover and rate.
            random_bytes = rng.integers(0, 256, size=message_length, dtype=np.uint8)
            message = random_bytes.tobytes().decode("latin-1")
            filename = f"{image.stem}_{rate_label}.png"
            sequential_path = sequential_folder / filename
            password_path = password_folder / filename

            embed_sequential(image, message, sequential_path)
            embed_password(image, message, password_path, password)
            sequential_success = extract_sequential(sequential_path, message_length) == message
            password_success = extract_password(password_path, message_length, password) == message

            methods = [
                ("Sequential", sequential_path, sequential_success),
                ("Password", password_path, password_success)
            ]

            for method, stego_path, extraction_success in methods:
                histogram = generate_histogram(stego_path)
                chi_square, p_value = chi_square_test(histogram)
                normalized_chi_square = chi_square / capacity_bits
                if original_chi_square > 0:
                    reduction = (original_chi_square - chi_square) / original_chi_square * 100
                else:
                    reduction = float("nan")

                modified_channels, modified_percentage, maximum_difference = measure_distortion(image, stego_path)

                experiment_records.append([
                    image.name, stego_path.name, method, rate_label,
                    capacity_bits, payload_bits, message_length, extraction_success,
                    chi_square, p_value, normalized_chi_square, reduction,
                    modified_channels, modified_percentage, maximum_difference
                ])
                histogram_records.append([
                    image.name, stego_path.name, method, rate_label, *histogram.tolist()
                ])
        if index % 5 == 0:
            print(f"Processed {index}/{len(cover_images)} covers")

    results_folder = Path("results")
    results_folder.mkdir(parents=True, exist_ok=True)
    results_path = results_folder / "batch_results.csv"
    histogram_path = results_folder / "batch_histograms.csv"

    with open(results_path, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow([
            "Cover Image", "Image Filename", "Method", "Embedding Rate",
            "Capacity Bits", "Payload Bits", "Payload Bytes", "Extraction Success",
            "Chi-Square", "P-Value", "Normalized Chi-Square", "Chi-Square Reduction",
            "Modified Channels", "Modified Percentage", "Maximum Difference"
        ])
        writer.writerows(experiment_records)

    with open(histogram_path, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["Cover Image", "Image Filename", "Method", "Embedding Rate", *range(256)])
        writer.writerows(histogram_records)

    print(f"\nBatch experiment complete! {len(experiment_records)} image records")
    print(f"Results saved to: {results_path}")
    print(f"Histograms saved to: {histogram_path}")


if __name__ == "__main__":
    batch_experiment("images/covers", "images/batch_sequential", "images/batch_password")
