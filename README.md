# DL- Developing a Deep Learning Model for NER using LSTM

## AIM
To develop an LSTM-based model for recognizing the named entities in the text.

## Problem Statement and Dataset


## DESIGN STEPS

Step 1 – Load the dataset: Read the NER dataset and group words and tags into sentences.

Step 2 – Preprocess the data: Convert words and tags into numerical IDs, then pad or truncate sequences to a consistent length.

Step 3 – Build the model: Create a bidirectional LSTM with an embedding layer, dropout, and an output layer for tag predictions.

Step 4 – Train and evaluate: Train the model with the Adam optimizer and cross-entropy loss, then measure its performance with a classification report.

Step 5 – Display the results: Plot the training and validation loss, and show predicted tags beside the true tags for a sample sentence.


## PROGRAM

### Name:Naveen R

### Register Number:212225040276


import warnings

import matplotlib.pyplot as plt
import pandas as pd
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset, DataLoader

warnings.filterwarnings("ignore", category=DeprecationWarning)

# Update this path if your dataset is stored elsewhere.
DATA_PATH = r"D:\ner_dataset.csv"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# Load and fill sentence labels down rows where needed.
data = pd.read_csv(DATA_PATH, encoding="latin1").ffill()

required_columns = {"Sentence #", "Word", "Tag"}
if not required_columns.issubset(data.columns):
    raise ValueError(f"CSV must contain these columns: {required_columns}")

# Build sentences as lists of (word, tag) pairs.
sentences = (
    data.groupby("Sentence #")[["Word", "Tag"]]
    .apply(lambda group: list(zip(group["Word"], group["Tag"])))
    .tolist()
)

# Create vocabularies. Index 0 is reserved for unknown words.
PAD_WORD = "ENDPAD"
PAD_TAG = "PAD"
UNKNOWN_WORD = "UNK"

words = data["Word"].dropna().unique().tolist()
tags = data["Tag"].dropna().unique().tolist()

if PAD_WORD not in words:
    words.append(PAD_WORD)
if UNKNOWN_WORD not in words:
    words.append(UNKNOWN_WORD)
if PAD_TAG not in tags:
    tags.append(PAD_TAG)

word2idx = {word: i + 1 for i, word in enumerate(words)}
word2idx[UNKNOWN_WORD] = 0
tag2idx = {tag: i for i, tag in enumerate(tags)}
idx2tag = {i: tag for tag, i in tag2idx.items()}

print("Unique words in corpus:", data["Word"].nunique())
print("Unique tags in corpus:", data["Tag"].nunique())
print("Tags:", [tag for tag in tags if tag != PAD_TAG])

# Convert sentences to IDs and truncate to a fixed maximum length.
max_len = 50
X = [
    [word2idx.get(word, word2idx[UNKNOWN_WORD]) for word, tag in sentence][:max_len]
    for sentence in sentences
]
y = [
    [tag2idx[tag] for word, tag in sentence][:max_len]
    for sentence in sentences
]

X_pad = pad_sequence(
    [torch.tensor(seq, dtype=torch.long) for seq in X],
    batch_first=True,
    padding_value=word2idx[PAD_WORD],
)
y_pad = pad_sequence(
    [torch.tensor(seq, dtype=torch.long) for seq in y],
    batch_first=True,
    padding_value=tag2idx[PAD_TAG],
)

X_train, X_test, y_train, y_test = train_test_split(
    X_pad, y_pad, test_size=0.2, random_state=1
)


class NERDataset(Dataset):
    def __init__(self, inputs, labels):
        self.inputs = inputs
        self.labels = labels

    def __len__(self):
        return len(self.inputs)

    def __getitem__(self, idx):
        return {
            "input_ids": self.inputs[idx],
            "labels": self.labels[idx],
        }


train_loader = DataLoader(
    NERDataset(X_train, y_train), batch_size=32, shuffle=True
)
test_loader = DataLoader(
    NERDataset(X_test, y_test), batch_size=32
)


class BiLSTMTagger(nn.Module):
    def __init__(self, vocab_size, target_size, embedding_dim=50, hidden_dim=100):
        super().__init__()
        self.embedding = nn.Embedding(
            vocab_size, embedding_dim, padding_idx=word2idx[PAD_WORD]
        )
        self.dropout = nn.Dropout(0.2)
        self.lstm = nn.LSTM(
            embedding_dim,
            hidden_dim,
            batch_first=True,
            bidirectional=True,
        )
        self.fc = nn.Linear(hidden_dim * 2, target_size)

    def forward(self, input_ids):
        x = self.embedding(input_ids)
        x = self.dropout(x)
        x, _ = self.lstm(x)
        return self.fc(x)


model = BiLSTMTagger(
    vocab_size=max(word2idx.values()) + 1,
    target_size=len(tag2idx),
).to(device)

loss_fn = nn.CrossEntropyLoss(ignore_index=tag2idx[PAD_TAG])
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)


def train_model(model, train_loader, test_loader, loss_fn, optimizer, epochs=3):
    train_losses = []
    val_losses = []

    for epoch in range(epochs):
        model.train()
        train_loss_total = 0.0

        for batch in train_loader:
            input_ids = batch["input_ids"].to(device)
            labels = batch["labels"].to(device)

            optimizer.zero_grad()
            outputs = model(input_ids)
            loss = loss_fn(outputs.reshape(-1, len(tag2idx)), labels.reshape(-1))
            loss.backward()
            optimizer.step()

            train_loss_total += loss.item()

        average_train_loss = train_loss_total / max(len(train_loader), 1)
        train_losses.append(average_train_loss)

        model.eval()
        val_loss_total = 0.0

        with torch.no_grad():
            for batch in test_loader:
                input_ids = batch["input_ids"].to(device)
                labels = batch["labels"].to(device)

                outputs = model(input_ids)
                loss = loss_fn(outputs.reshape(-1, len(tag2idx)), labels.reshape(-1))
                val_loss_total += loss.item()

        average_val_loss = val_loss_total / max(len(test_loader), 1)
        val_losses.append(average_val_loss)

        print(
            f"Epoch {epoch + 1}/{epochs}, "
            f"Train Loss: {average_train_loss:.4f}, "
            f"Val Loss: {average_val_loss:.4f}"
        )

    return train_losses, val_losses


def evaluate_model(model, test_loader):
    model.eval()
    true_tags = []
    pred_tags = []

    with torch.no_grad():
        for batch in test_loader:
            input_ids = batch["input_ids"].to(device)
            labels = batch["labels"].to(device)

            outputs = model(input_ids)
            predictions = torch.argmax(outputs, dim=-1)

            for label_row, prediction_row in zip(labels, predictions):
                for true_id, pred_id in zip(label_row, prediction_row):
                    true_id = true_id.item()
                    pred_id = pred_id.item()

                    # Exclude padding and "O" labels from the entity report.
                    if true_id != tag2idx[PAD_TAG] and idx2tag[true_id] != "O":
                        true_tags.append(idx2tag[true_id])
                        pred_tags.append(idx2tag[pred_id])

    entity_tags = [tag for tag in tags if tag not in {"O", PAD_TAG}]

    print(
        classification_report(
            true_tags,
            pred_tags,
            labels=entity_tags,
            zero_division=0,
        )
    )


train_losses, val_losses = train_model(
    model,
    train_loader,
    test_loader,
    loss_fn,
    optimizer,
    epochs=3,
)

evaluate_model(model, test_loader)

history_df = pd.DataFrame(
    {"Training loss": train_losses, "Validation loss": val_losses}
)
history_df.plot(title="Loss Over Epochs")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.grid(True)
plt.tight_layout()
plt.show()

# Display predictions for one test sentence, if available.
if len(X_test) > 0:
    sample_index = min(125, len(X_test) - 1)

    model.eval()
    sample = X_test[sample_index].unsqueeze(0).to(device)

    with torch.no_grad():
        output = model(sample)
        predictions = torch.argmax(output, dim=-1).squeeze(0).cpu().tolist()

    true_ids = y_test[sample_index].tolist()
    word_ids = X_test[sample_index].tolist()

    print(f"{'Word':<15} {'True':<10} Pred")
    print("-" * 40)

    for word_id, true_id, pred_id in zip(word_ids, true_ids, predictions):
        if word_id == word2idx[PAD_WORD]:
            continue

        word = words[word_id - 1] if word_id > 0 else UNKNOWN_WORD
        true_label = idx2tag[true_id]
        predicted_label = idx2tag[pred_id]

        print(f"{word:<15} {true_label:<10} {predicted_label}")

### OUTPUT

<img width="886" height="682" alt="Screenshot 2026-11-30 104903" src="https://github.com/user-
attachments/assets/c6049b50-379a-47f5-964f-5b7135efea0c" />


<img width="480" height="647" alt="Screenshot 2026-11-30 104911" src="https://github.com/user-
attachments/assets/7af2c539-d062-4e2a-b565-43fb5f6f6bf8" />

## Loss Vs Epoch Plot

Include your plot here

### Sample Text Prediction
Include your sample text prediction here

## RESULT
Include your result here
