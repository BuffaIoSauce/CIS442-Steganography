from pathlib import Path
import numpy as np
import csv


def evaluate_detection(results_path):

    # Load experimental results
    with open(results_path, "r", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        records = list(reader)

    # Identify unique cover images
    cover_images = sorted(set(
        row["Cover Image"] for row in records
    ))

    if len(cover_images) != 50:
        raise ValueError("Detection testing requires 50 distinct cover images")

    # Reproducible dataset split
    rng = np.random.default_rng(42)
    shuffled_covers = rng.permutation(cover_images)

    calibration_covers = shuffled_covers[:20]
    testing_covers = shuffled_covers[20:]


    # Collect original calibration image scores
    calibration_scores = []

    for row in records:

        if (
            row["Method"] == "Original"
            and row["Cover Image"] in calibration_covers
        ):

            score = float(row["Normalized Chi-Square"])
            calibration_scores.append(score)

    # Establish threshold targeting 5% FPR
    calibration_scores.sort()

    target_fpr = 0.05

    false_positive_limit = int(
        len(calibration_scores) * target_fpr
    )

    threshold = calibration_scores[false_positive_limit]

    # Calculate actual calibration FPR
    calibration_false_positives = sum(
        score < threshold for score in calibration_scores
    )

    calibration_fpr = (
        calibration_false_positives
        / len(calibration_scores)
    ) * 100


    # Collect testing records
    testing_records = []

    for row in records:

        if row["Cover Image"] in testing_covers:
            testing_records.append(row)

    # Evaluate false positives on original test covers
    false_positives = 0
    original_count = 0

    for row in testing_records:

        if row["Method"] == "Original":

            original_count += 1
            score = float(row["Normalized Chi-Square"])

            if score < threshold:
                false_positives += 1

    testing_fpr = (
        false_positives / original_count
    ) * 100


    # Evaluate stego image detection
    methods = ["Sequential", "Password"]
    embedding_rates = [10, 50, 90]

    detection_records = []

    for method in methods:

        for rate in embedding_rates:

            detected = 0
            total = 0

            for row in testing_records:

                if (
                    row["Method"] == method
                    and int(row["Embedding Rate"]) == rate
                ):

                    total += 1
                    score = float(row["Normalized Chi-Square"])

                    if score < threshold:
                        detected += 1

            detection_rate = (detected / total) * 100


            detection_records.append([
                method,
                rate,
                detected,
                total,
                detection_rate,
                threshold,
                target_fpr * 100,
                calibration_fpr,
                testing_fpr
            ])

    # Return detection results for the combined report.
    columns = [
        "Method", "Embedding Rate", "Detected Images", "Total Images",
        "Detection Rate", "Detection Threshold", "Target FPR",
        "Calibration FPR", "Testing FPR"
    ]
    detection_rows = [dict(zip(columns, row)) for row in detection_records]

    # Export dataset partition assignments
    split_path = Path("results/dataset_split.csv")

    with open(split_path, "w", newline="", encoding="utf-8") as file:

        writer = csv.writer(file)
        writer.writerow(["Cover Image", "Partition"])

        for image in calibration_covers:
            writer.writerow([image, "Calibration"])

        for image in testing_covers:
            writer.writerow([image, "Testing"])

    return detection_rows
