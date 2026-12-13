from pathlib import Path
import csv
import numpy as np
import matplotlib.pyplot as plt
from image_analysis import pixel_difference
from detection import evaluate_detection


METHODS = ["Sequential", "Password"]
RATES = [10, 50, 90]


def read_csv(path):
    with open(path, encoding="utf-8") as file:
        return list(csv.DictReader(file))


def summarize_results(results_path, detection_rows):
    records = read_csv(results_path)
    final_rows = []
    columns = ["Chi-Square", "Normalized Chi-Square", "Chi-Square Reduction", "Modified Percentage"]

    for method in METHODS:
        for rate in RATES:
            matching = [row for row in records
                        if row["Method"] == method and int(row["Embedding Rate"]) == rate]
            total = len(matching)
            if total == 0:
                raise ValueError(f"No records for {method}, {rate}%")

            row = {"Method": method, "Embedding Rate": rate, "Total Experiments": total}
            for column in columns:
                row[f"Average {column}"] = np.mean([float(item[column]) for item in matching])
            successes = sum(item["Extraction Success"].strip().lower() == "true" for item in matching)
            row["Extraction Success Rate"] = successes / total * 100

            # Match the held-out detection results to the same method and rate.
            detection = next(item for item in detection_rows
                             if item["Method"] == method and item["Embedding Rate"] == rate)
            row.update(detection)
            final_rows.append(row)

    with open("results/final_results.csv", "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(final_rows[0]))
        writer.writeheader()
        writer.writerows(final_rows)
    return final_rows


def generate_difference_comparison():
    original = sorted(Path("images/covers").glob("*.png"))[0]
    fig, axes = plt.subplots(2, 3, figsize=(10, 8))

    for i, method in enumerate(METHODS):
        label = "Password-derived" if method == "Password" else method
        for j, rate in enumerate(RATES):
            stego = Path(f"images/batch_{method.lower()}/{original.stem}_{rate}.png")
            difference = pixel_difference(original, stego)
            amplified = np.clip(difference * 255, 0, 255).astype(np.uint8)
            axes[i, j].imshow(amplified, interpolation="nearest")
            axes[i, j].set_title(f"{label} - {rate}%")
            axes[i, j].axis("off")

    fig.suptitle(f"{original.name} - Amplified RGB Differences (255x)")
    # This is a display-sized comparison, not a full-resolution difference image.
    save_graph("difference_comparison.png")


def save_graph(filename):
    output_folder = Path("results/graphs")
    output_folder.mkdir(parents=True, exist_ok=True)
    output_path = output_folder / filename
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()
    print(f"Graph saved to: {output_path}")


def generate_comparison_graph(records, column, ylabel, title, filename):
    x = np.arange(len(RATES))
    width = 0.35
    plt.figure(figsize=(10, 6))

    for method, offset, label in [("Sequential", -width / 2, "Sequential"),
                                  ("Password", width / 2, "Password-derived")]:
        values = []
        for rate in RATES:
            row = next(row for row in records
                       if row["Method"] == method and int(row["Embedding Rate"]) == rate)
            values.append(float(row[column]))
        plt.bar(x + offset, values, width, label=label)

    plt.xticks(x, [f"{rate}%" for rate in RATES])
    plt.xlabel("Embedding Rate")
    plt.ylabel(ylabel)
    plt.title(title)
    plt.legend()
    plt.grid(axis="y", alpha=0.3)
    save_graph(filename)


def generate_statistical_graphs():
    records = read_csv("results/final_results.csv")
    calibration_fpr = float(records[0]["Calibration FPR"])
    testing_fpr = float(records[0]["Testing FPR"])

    generate_comparison_graph(records, "Average Chi-Square Reduction",
                              "Average Chi-Square Reduction (%)",
                              "Chi-Square Reduction by Embedding Method", "chi_square_reduction.png")
    generate_comparison_graph(records, "Detection Rate", "Detection Rate (%)",
                              f"Detection Rate ({calibration_fpr:.2f}% Calibration FPR, {testing_fpr:.2f}% Test FPR)",
                              "detection_rate.png")


def generate_histogram_comparisons():
    records = read_csv("results/batch_histograms.csv")
    cover_name = min(row["Cover Image"] for row in records)
    # Keep only the representative cover and its six stego versions.
    histograms = {}
    for row in records:
        if row["Cover Image"] == cover_name:
            key = (row["Method"], int(row["Embedding Rate"]))
            histograms[key] = [int(row[str(i)]) for i in range(256)]

    for rate in RATES:
        counts = [histograms[("Original", 0)], histograms[("Sequential", rate)],
                  histograms[("Password", rate)]]
        maximum_count = max(max(histogram) for histogram in counts)
        fig, axes = plt.subplots(3, 1, figsize=(12, 9), sharex=True, sharey=True)

        for ax, histogram, title in zip(axes, counts, ["Original Cover", "Sequential LSB", "Password-Derived LSB"]):
            ax.bar(range(256), histogram)
            ax.set_title(title)
            ax.set_ylabel("Frequency")
            ax.set_ylim(0, maximum_count * 1.05)
            ax.set_xlim(-0.5, 255.5)

        axes[2].set_xlabel("RGB Channel Intensity")
        fig.suptitle(f"{cover_name} - Histogram Comparison ({rate}% Embedding)")
        save_graph(f"histogram_{rate}.png")


def generate_visualizations():
    generate_difference_comparison()
    generate_statistical_graphs()
    generate_histogram_comparisons()


def print_summary(results_path, final_rows):
    records = read_csv(results_path)
    covers = [row for row in records if row["Method"] == "Original"]
    stego = [row for row in records if row["Method"] != "Original"]
    capacity_mb = sum(int(row["Capacity Bits"]) // 8 for row in covers) / 1_000_000
    successes = sum(row["Extraction Success"].strip().lower() == "true" for row in stego)
    maximum = max(int(row["Maximum Difference"]) for row in stego)

    print("\n--- EXPERIMENT RESULTS ---")
    print(f"Cover images:          {len(covers)}")
    print(f"Embedding experiments: {len(stego)}")
    print(f"Maximum capacity:      {capacity_mb:.2f} MB")
    print(f"Successful extractions: {successes}/{len(stego)}")
    print(f"Maximum channel change: {maximum}")

    first = final_rows[0]
    print("\n--- DETECTION RESULTS ---")
    print(f"Threshold:       {first['Detection Threshold']:.9f}")
    print(f"Calibration FPR: {first['Calibration FPR']:.2f}%")
    print(f"Testing FPR:     {first['Testing FPR']:.2f}%")
    print("\nRate     Sequential    Password-derived")
    rates = {(row["Method"], row["Embedding Rate"]): row["Detection Rate"] for row in final_rows}
    for rate in RATES:
        print(f"{rate:>2}%      {rates['Sequential', rate]:>8.2f}%    {rates['Password', rate]:>8.2f}%")
    print("\nResults saved to: results/")


def run_reporting(results_path="results/batch_results.csv"):
    detection_rows = evaluate_detection(results_path)
    final_rows = summarize_results(results_path, detection_rows)
    generate_visualizations()
    print_summary(results_path, final_rows)


if __name__ == "__main__":
    run_reporting()
