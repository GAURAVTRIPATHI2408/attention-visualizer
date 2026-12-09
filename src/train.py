
import random
import yaml
import torch
import torch.nn as nn

from pathlib import Path
from datasets import load_from_disk
from torch.utils.data import Dataset, DataLoader
from src.dataset import Vocabulary, PAD_TOKEN
from src.model import Encoder, Decoder, Seq2Seq


# -----------------------------
# 1. Configuration
# -----------------------------

with open("config.yaml", "r", encoding="utf-8") as file:
    config = yaml.safe_load(file)

SEED = config["training"]["random_seed"]
random.seed(SEED)
torch.manual_seed(SEED)

DEVICE = torch.device("cpu")

print("Using device:", DEVICE)


# -----------------------------
# 2. Load processed dataset
# -----------------------------

print("\nLoading processed dataset...")

dataset_path = Path(config["paths"]["processed_data"]) / "opus_books_processed"
dataset = load_from_disk(str(dataset_path))

train_data = dataset["train"]
val_data = dataset["validation"]

print("Training samples:", len(train_data))
print("Validation samples:", len(val_data))


# -----------------------------
# 3. Build vocabularies
# -----------------------------

print("\nBuilding English vocabulary...")

max_vocab_size = config["data"]["max_vocab_size"]

source_vocab = Vocabulary(max_size=max_vocab_size)
source_vocab.build_vocabulary(train_data["en"])

print("\nBuilding French vocabulary...")

target_vocab = Vocabulary(max_size=max_vocab_size)
target_vocab.build_vocabulary(train_data["fr"])

source_pad_idx = source_vocab.word2idx[PAD_TOKEN]
target_pad_idx = target_vocab.word2idx[PAD_TOKEN]

print("English vocabulary size:", len(source_vocab))
print("French vocabulary size:", len(target_vocab))


# -----------------------------
# 4. PyTorch Dataset
# -----------------------------

class TranslationDataset(Dataset):

    def __init__(self, data, source_vocab, target_vocab):
        self.data = data
        self.source_vocab = source_vocab
        self.target_vocab = target_vocab

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        english = self.data[index]["en"]
        french = self.data[index]["fr"]

        source = self.source_vocab.encode(english)
        target = self.target_vocab.encode(french)

        return torch.tensor(source), torch.tensor(target)


# -----------------------------
# 5. Padding and DataLoader
# -----------------------------

def collate_fn(batch):

    sources, targets = zip(*batch)

    sources = nn.utils.rnn.pad_sequence(
        sources,
        batch_first=True,
        padding_value=source_pad_idx
    )

    targets = nn.utils.rnn.pad_sequence(
        targets,
        batch_first=True,
        padding_value=target_pad_idx
    )

    return sources, targets


train_dataset = TranslationDataset(
    train_data, source_vocab, target_vocab
)

val_dataset = TranslationDataset(
    val_data, source_vocab, target_vocab
)

batch_size = config["training"]["batch_size"]

train_loader = DataLoader(
    train_dataset,
    batch_size=batch_size,
    shuffle=True,
    collate_fn=collate_fn
)

val_loader = DataLoader(
    val_dataset,
    batch_size=batch_size,
    shuffle=False,
    collate_fn=collate_fn
)

print("\nDataLoaders created successfully!")
print("Training batches:", len(train_loader))
print("Validation batches:", len(val_loader))


# -----------------------------
# 6. Create Seq2Seq model
# -----------------------------

embedding_dim = config["model"]["embedding_dim"]
hidden_dim = config["model"]["hidden_dim"]
num_layers = config["model"]["num_layers"]
dropout = config["model"]["dropout"]

encoder = Encoder(
    len(source_vocab),
    embedding_dim,
    hidden_dim,
    num_layers,
    dropout,
    source_pad_idx
)

decoder = Decoder(
    len(target_vocab),
    embedding_dim,
    hidden_dim,
    num_layers,
    dropout,
    target_pad_idx
)

model = Seq2Seq(
    encoder,
    decoder,
    source_pad_idx,
    DEVICE
).to(DEVICE)

print("\nSeq2Seq model created successfully!")


# -----------------------------
# 7. Optimizer and Loss
# -----------------------------

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=config["training"]["learning_rate"]
)

criterion = nn.CrossEntropyLoss(
    ignore_index=target_pad_idx
)


# -----------------------------
# 8. Training function
# -----------------------------

def train_one_epoch(model, loader, optimizer, criterion):

    model.train()
    total_loss = 0

    for sources, targets in loader:

        sources = sources.to(DEVICE)
        targets = targets.to(DEVICE)

        optimizer.zero_grad()

        outputs, attention = model(
            sources,
            targets,
            config["training"]["teacher_forcing_ratio"]
        )

        output_dim = outputs.shape[-1]

        outputs = outputs[:, 1:, :].reshape(-1, output_dim)
        targets = targets[:, 1:].reshape(-1)

        loss = criterion(outputs, targets)

        loss.backward()

        torch.nn.utils.clip_grad_norm_(
            model.parameters(), max_norm=1.0
        )

        optimizer.step()

        total_loss += loss.item()

    return total_loss / len(loader)


# -----------------------------
# 9. Validation function
# -----------------------------

def evaluate(model, loader, criterion):

    model.eval()
    total_loss = 0

    with torch.no_grad():

        for sources, targets in loader:

            sources = sources.to(DEVICE)
            targets = targets.to(DEVICE)

            outputs, attention = model(
                sources,
                targets,
                teacher_forcing_ratio=0
            )

            output_dim = outputs.shape[-1]

            outputs = outputs[:, 1:, :].reshape(-1, output_dim)
            targets = targets[:, 1:].reshape(-1)

            loss = criterion(outputs, targets)

            total_loss += loss.item()

    return total_loss / len(loader)


# -----------------------------
# 10. Training loop
# -----------------------------

epochs = config["training"]["epochs"]
best_val_loss = float("inf")

model_path = Path(config["paths"]["model"])
model_path.parent.mkdir(parents=True, exist_ok=True)

vocab_path = Path("models/vocabularies.pth")

print("\nStarting model training...\n")

for epoch in range(epochs):

    train_loss = train_one_epoch(
        model, train_loader, optimizer, criterion
    )

    val_loss = evaluate(
        model, val_loader, criterion
    )

    print(
        f"Epoch [{epoch + 1}/{epochs}] "
        f"| Train Loss: {train_loss:.4f} "
        f"| Validation Loss: {val_loss:.4f}"
    )

    if val_loss < best_val_loss:

        best_val_loss = val_loss

        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "source_vocab_size": len(source_vocab),
                "target_vocab_size": len(target_vocab),
                "embedding_dim": embedding_dim,
                "hidden_dim": hidden_dim,
                "num_layers": num_layers,
                "dropout": dropout,
                "source_pad_idx": source_pad_idx,
                "target_pad_idx": target_pad_idx
            },
            model_path
        )

        torch.save(
            {
                "source_vocab": source_vocab,
                "target_vocab": target_vocab
            },
            vocab_path
        )

        print("Best model and vocabularies saved!")

print("\nTraining completed!")
print("Best validation loss:", best_val_loss)
print("Model saved at:", model_path)
