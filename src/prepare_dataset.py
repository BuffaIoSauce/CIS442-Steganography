from PIL import Image
from pathlib import Path
import hashlib
import csv


def calculate_hash(file_path):
    sha256 = hashlib.sha256()

    with open(file_path, "rb") as file:
        sha256.update(file.read())

    return sha256.hexdigest()


def prepare_dataset(source_folder, output_folder):

    source_folder = Path(source_folder)
    output_folder = Path(output_folder)

    output_folder.mkdir(parents=True, exist_ok=True)

    source_images = sorted(
        image for image in source_folder.iterdir()
        if image.is_file() and image.suffix.lower() in {".jpg", ".jpeg"}
    )

    if len(source_images) != 50:
        raise ValueError(f"Expected 50 JPEG source images, found {len(source_images)}")

    expected_covers = {f"{image.stem}.png" for image in source_images}
    if len({name.lower() for name in expected_covers}) != 50:
        raise ValueError("Source images must have unique filenames (without extensions)")

    unexpected_covers = {image.name for image in output_folder.glob("*.png")} - expected_covers
    if unexpected_covers:
        raise ValueError("Unexpected PNG covers found. Use a separate, clean project folder for a different dataset.")

    print("Source images found:", len(source_images))

    total_capacity = 0
    dataset_records = []

    for image in source_images:
        output_name = f"{image.stem}.png"
        output_path = output_folder / output_name

        with Image.open(image) as img:

            img = img.convert("RGB")

            width = img.width
            height = img.height

            capacity_bits = width * height * 3
            capacity_bytes = capacity_bits // 8

            total_capacity += capacity_bits

            if not output_path.exists():
                img.save(output_path, "PNG")
            else:
                with Image.open(output_path) as existing:
                    if existing.size != img.size or existing.convert("RGB").tobytes() != img.tobytes():
                        raise ValueError(
                            f"Existing cover does not match: {output_path}"
                        )

        source_hash = calculate_hash(image)
        png_hash = calculate_hash(output_path)

        dataset_records.append([
            image.name,
            output_name,
            width,
            height,
            capacity_bits,
            capacity_bytes,
            source_hash,
            png_hash
        ])

    print(f"Prepared {len(dataset_records)} covers; total capacity: {total_capacity:,} bits")

    manifest_path = Path("documentation/dataset_manifest.csv")

    manifest_path.parent.mkdir(parents=True, exist_ok=True)

    with open(manifest_path, "w", newline="", encoding="utf-8") as file:

        writer = csv.writer(file)

        writer.writerow([
            "Source Filename",
            "PNG Filename",
            "Width",
            "Height",
            "Capacity (bits)",
            "Capacity (bytes)",
            "Source SHA-256",
            "PNG SHA-256"
        ])

        writer.writerows(dataset_records)

    print(f"Manifest saved to: {manifest_path}")


if __name__ == "__main__":
    prepare_dataset("images/source", "images/covers")