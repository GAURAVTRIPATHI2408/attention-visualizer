
import torch
import yaml

from src.dataset import Vocabulary, SOS_TOKEN, EOS_TOKEN
from src.model import Encoder, Decoder, Seq2Seq


# Reduce CPU thread usage to save memory
torch.set_num_threads(1)
torch.set_num_interop_threads(1)


# Load configuration
with open("config.yaml", "r", encoding="utf-8") as file:
    config = yaml.safe_load(file)


DEVICE = torch.device("cpu")


# Load saved vocabularies
print("Loading vocabularies...")

vocab_data = torch.load(
    "models/vocabularies.pth",
    map_location="cpu",
    weights_only=False
)

source_vocab = vocab_data["source_vocab"]
target_vocab = vocab_data["target_vocab"]

del vocab_data


# Load trained model
print("Loading trained model...")

checkpoint = torch.load(
    config["paths"]["model"],
    map_location=DEVICE,
    weights_only=True
)


encoder = Encoder(
    checkpoint["source_vocab_size"],
    checkpoint["embedding_dim"],
    checkpoint["hidden_dim"],
    checkpoint["num_layers"],
    checkpoint["dropout"],
    checkpoint["source_pad_idx"]
)

decoder = Decoder(
    checkpoint["target_vocab_size"],
    checkpoint["embedding_dim"],
    checkpoint["hidden_dim"],
    checkpoint["num_layers"],
    checkpoint["dropout"],
    checkpoint["target_pad_idx"]
)


model = Seq2Seq(
    encoder,
    decoder,
    checkpoint["source_pad_idx"],
    DEVICE
).to(DEVICE)


model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

print("Model loaded successfully!")


# Translation function
def translate_sentence(sentence, max_length=30):

    model.eval()

    tokens = source_vocab.encode(sentence)

    source_tensor = torch.tensor(
        tokens,
        dtype=torch.long
    ).unsqueeze(0).to(DEVICE)

    source_mask = source_tensor != checkpoint["source_pad_idx"]

    attention_list = []

    with torch.inference_mode():

        encoder_outputs, hidden = model.encoder(source_tensor)

        input_token = torch.tensor(
            [target_vocab.word2idx[SOS_TOKEN]],
            dtype=torch.long
        ).to(DEVICE)

        translated_tokens = []

        for _ in range(max_length):

            prediction, hidden, attention = model.decoder(
                input_token,
                hidden,
                encoder_outputs,
                source_mask
            )

            attention_list.append(
                attention.squeeze(0).cpu().numpy()
            )

            predicted_id = prediction.argmax(dim=1).item()

            if predicted_id == target_vocab.word2idx[EOS_TOKEN]:
                break

            translated_tokens.append(predicted_id)

            input_token = torch.tensor(
                [predicted_id],
                dtype=torch.long
            ).to(DEVICE)

    translation = target_vocab.decode(translated_tokens)

    source_tokens = [
        source_vocab.idx2word[token_id]
        for token_id in tokens
    ]

    return translation, source_tokens, attention_list


# Test translation
if __name__ == "__main__":

    print("\nEnglish to French Translation")

    sentence = input("Enter an English sentence: ")

    translation, source_tokens, attention = translate_sentence(sentence)

    print("\nEnglish:", sentence)
    print("French:", translation)

    print("Source tokens:", source_tokens)
    print("Generated attention steps:", len(attention))
