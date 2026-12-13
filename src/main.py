from prepare_dataset import prepare_dataset
from batch_experiment import batch_experiment
from reporting import run_reporting


def main():
    print("CIS 442 - LSB Steganography Project")
    print("\n--- Dataset Preparation ---")
    prepare_dataset("images/source", "images/covers")

    print("\n--- Batch Experiments ---")
    batch_experiment("images/covers", "images/batch_sequential", "images/batch_password")

    print("\n--- Generating Results ---")
    run_reporting()


if __name__ == "__main__":
    main()
