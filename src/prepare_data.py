
from datasets import load_dataset, DatasetDict, Dataset
from pathlib import Path
import yaml
import random


# Load configuration
with open("config.yaml", "r", encoding="utf-8") as file:
    config = yaml.safe_load(file)


def prepare_dataset():

    print("Loading OPUS Books English-French dataset...")

    # Load downloaded dataset
    raw_path = Path(config["paths"]["raw_data"]) / "opus_books"
    dataset = load_dataset(str(raw_path))

    data = dataset["train"]

    max_samples = config["data"]["max_samples"]
    max_length = config["data"]["max_sentence_length"]
    seed = config["training"]["random_seed"]

    print(f"Original dataset size: {len(data)}")

    # Shuffle complete dataset (do not select 10,000 yet)
    data = data.shuffle(seed=seed)

    # Clean sentence pairs
    cleaned_data = []

    for item in data:

        translation = item["translation"]

        english = translation.get("en", "").strip()
        french = translation.get("fr", "").strip()

        # Remove empty sentences
        if not english or not french:
            continue

        # Remove sentences longer than configured limit
        if len(english.split()) > max_length:
            continue

        if len(french.split()) > max_length:
            continue

        cleaned_data.append({
            "en": english,
            "fr": french
        })

        # Stop after collecting required valid samples
        if len(cleaned_data) == max_samples:
            break

    print(f"Valid sentence pairs selected: {len(cleaned_data)}")

    # Shuffle selected data
    random.seed(seed)
    random.shuffle(cleaned_data)

    # Calculate dataset splits
    total = len(cleaned_data)

    train_end = int(total * config["data"]["train_ratio"])
    val_end = train_end + int(total * config["data"]["validation_ratio"])

    train_data = cleaned_data[:train_end]
    val_data = cleaned_data[train_end:val_end]
    test_data = cleaned_data[val_end:]

    # Create train, validation and test datasets
    processed_dataset = DatasetDict({
        "train": Dataset.from_list(train_data),
        "validation": Dataset.from_list(val_data),
        "test": Dataset.from_list(test_data)
    })

    # Save processed dataset
    output_path = Path(config["paths"]["processed_data"])
    output_path.mkdir(parents=True, exist_ok=True)

    save_path = output_path / "opus_books_processed"

    processed_dataset.save_to_disk(str(save_path))

    # Display final results
    print("\nDataset preparation completed!")

    print(processed_dataset)

    print("\nFinal dataset summary:")
    print(f"Total pairs: {total}")
    print(f"Training pairs: {len(train_data)}")
    print(f"Validation pairs: {len(val_data)}")
    print(f"Testing pairs: {len(test_data)}")

    print(f"\nDataset saved at: {save_path}")


if __name__ == "__main__":
    prepare_dataset()
