import os
import random
import numpy as np
import pandas as pd

import torch
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    get_linear_schedule_with_warmup,
)

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    classification_report,
)

CONFIG = {
    "data_dir": "data",
    "model_save_dir": "model",

    # Faster lightweight model
    "bert_model": "prajjwal1/bert-tiny",

    # Faster training settings
    "max_length": 64,
    "batch_size": 8,
    "epochs": 1,
    "learning_rate": 2e-5,

    "warmup_ratio": 0.1,
    "test_size": 0.2,
    "val_size": 0.1,
    "seed": 42,

    # Smaller dataset for fast experimentation
    "max_samples": 2000,
}


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_data(data_dir: str, max_samples=None):
    true_path = os.path.join(data_dir, "True.csv")
    fake_path = os.path.join(data_dir, "Fake.csv")

    print("Loading dataset...")
    true_df = pd.read_csv(true_path)
    fake_df = pd.read_csv(fake_path)

    true_df["label"] = 1
    fake_df["label"] = 0

    df = pd.concat([true_df, fake_df], ignore_index=True)

    if max_samples and len(df) > max_samples:
        df = df.sample(n=max_samples, random_state=42).reset_index(drop=True)

    return df


def preprocess_text(df):
    df["combined"] = (
        df["title"].fillna("") + " " + df["text"].fillna("")
    ).str.lower()

    df["combined"] = (
        df["combined"]
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
    )

    return df


class FakeNewsDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_length):
        self.encodings = tokenizer(
            texts,
            truncation=True,
            padding=True,
            max_length=max_length,
        )

        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        item = {
            key: torch.tensor(val[idx])
            for key, val in self.encodings.items()
        }

        item["labels"] = torch.tensor(self.labels[idx])
        return item


def train_epoch(model, loader, optimizer, scheduler, device):
    model.train()

    total_loss = 0
    correct = 0
    total = 0

    for step, batch in enumerate(loader):
        batch = {k: v.to(device) for k, v in batch.items()}

        optimizer.zero_grad()

        outputs = model(**batch)

        loss = outputs.loss
        logits = outputs.logits

        loss.backward()

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)

        optimizer.step()
        scheduler.step()

        total_loss += loss.item()

        preds = logits.argmax(dim=1)

        correct += (preds == batch["labels"]).sum().item()
        total += batch["labels"].size(0)

        if (step + 1) % 10 == 0:
            print(f"Step {step+1}/{len(loader)} | Loss: {loss.item():.4f}")

    return total_loss / len(loader), correct / total


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()

    total_loss = 0
    all_preds = []
    all_labels = []

    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}

        outputs = model(**batch)

        total_loss += outputs.loss.item()

        preds = outputs.logits.argmax(dim=1)

        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(batch["labels"].cpu().numpy())

    accuracy = accuracy_score(all_labels, all_preds)

    precision, recall, f1, _ = precision_recall_fscore_support(
        all_labels,
        all_preds,
        average="weighted",
        zero_division=0,
    )

    return accuracy, precision, recall, f1


def main():
    set_seed(CONFIG["seed"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"Using device: {device}")

    df = load_data(CONFIG["data_dir"], CONFIG["max_samples"])
    df = preprocess_text(df)

    texts = df["combined"].tolist()
    labels = df["label"].tolist()

    X_train, X_test, y_train, y_test = train_test_split(
        texts,
        labels,
        test_size=CONFIG["test_size"],
        stratify=labels,
        random_state=CONFIG["seed"],
    )

    X_train, X_val, y_train, y_val = train_test_split(
        X_train,
        y_train,
        test_size=CONFIG["val_size"],
        stratify=y_train,
        random_state=CONFIG["seed"],
    )

    tokenizer = AutoTokenizer.from_pretrained(CONFIG["bert_model"])

    train_ds = FakeNewsDataset(
        X_train,
        y_train,
        tokenizer,
        CONFIG["max_length"],
    )

    val_ds = FakeNewsDataset(
        X_val,
        y_val,
        tokenizer,
        CONFIG["max_length"],
    )

    test_ds = FakeNewsDataset(
        X_test,
        y_test,
        tokenizer,
        CONFIG["max_length"],
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=CONFIG["batch_size"],
        shuffle=True,
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=CONFIG["batch_size"],
    )

    test_loader = DataLoader(
        test_ds,
        batch_size=CONFIG["batch_size"],
    )

    model = AutoModelForSequenceClassification.from_pretrained(
        CONFIG["bert_model"],
        num_labels=2,
    )

    model.to(device)

    total_steps = len(train_loader) * CONFIG["epochs"]

    scheduler = get_linear_schedule_with_warmup(
        AdamW(model.parameters(), lr=CONFIG["learning_rate"]),
        num_warmup_steps=int(total_steps * CONFIG["warmup_ratio"]),
        num_training_steps=total_steps,
    )

    optimizer = AdamW(
        model.parameters(),
        lr=CONFIG["learning_rate"],
    )

    best_f1 = 0

    for epoch in range(CONFIG["epochs"]):
        print(f"\nEpoch {epoch+1}/{CONFIG['epochs']}")

        train_loss, train_acc = train_epoch(
            model,
            train_loader,
            optimizer,
            scheduler,
            device,
        )

        val_acc, val_prec, val_rec, val_f1 = evaluate(
            model,
            val_loader,
            device,
        )

        print(f"Train Loss: {train_loss:.4f}")
        print(f"Train Acc : {train_acc:.4f}")
        print(f"Val Acc   : {val_acc:.4f}")
        print(f"Val F1    : {val_f1:.4f}")

        if val_f1 > best_f1:
            best_f1 = val_f1

            os.makedirs(CONFIG["model_save_dir"], exist_ok=True)

            model.save_pretrained(CONFIG["model_save_dir"])
            tokenizer.save_pretrained(CONFIG["model_save_dir"])

            print("Model saved!")

    print("\nTesting best model...")

    model = AutoModelForSequenceClassification.from_pretrained(
        CONFIG["model_save_dir"]
    ).to(device)

    test_acc, test_prec, test_rec, test_f1 = evaluate(
        model,
        test_loader,
        device,
    )

    print("\nFinal Results")
    print(f"Accuracy : {test_acc:.4f}")
    print(f"Precision: {test_prec:.4f}")
    print(f"Recall   : {test_rec:.4f}")
    print(f"F1 Score : {test_f1:.4f}")


if __name__ == "__main__":
    main()
