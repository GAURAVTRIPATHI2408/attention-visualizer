
import re

from datasets import load_from_disk
from sacrebleu import corpus_bleu

from src.translate import translate_sentence


def detokenize(text):
    text = re.sub(r"\s+([,.!?;:])", r"\1", text)
    text = re.sub(r"([\(\[\{])\s+", r"\1", text)
    text = re.sub(r"\s+([\)\]\}])", r"\1", text)
    return text.strip()


def evaluate_model():

    print("\nLoading test dataset...")

    dataset = load_from_disk(
        "data/processed/opus_books_processed"
    )

    test_data = dataset["test"]

    predictions = []
    references = []

    print("Evaluating model on test dataset...")
    print("Total test sentences:", len(test_data))

    for index, item in enumerate(test_data):

        english = item["en"]
        french_reference = item["fr"]

        predicted_french, _, _ = translate_sentence(english)

        predicted_french = detokenize(predicted_french)
        french_reference = detokenize(french_reference)

        predictions.append(predicted_french)
        references.append(french_reference)

        if (index + 1) % 100 == 0:
            print(
                f"Processed {index + 1}/{len(test_data)} sentences"
            )

    bleu = corpus_bleu(
        predictions,
        [references]
    )

    print("\n========== EVALUATION RESULTS ==========")
    print("Total test sentences:", len(test_data))
    print(f"BLEU Score: {bleu.score:.2f}")

    print("\nSample translations:")

    for index in range(min(5, len(test_data))):

        print("\nEnglish:", test_data[index]["en"])
        print("Reference:", references[index])
        print("Predicted:", predictions[index])

    print("\nEvaluation completed!")


if __name__ == "__main__":
    evaluate_model()
