import argparse
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

MODEL_DIR = "model"
MAX_LENGTH = 64
LABELS = {0: "FAKE", 1: "REAL"}


def load_model():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model.to(device)
    model.eval()

    return tokenizer, model, device


@torch.no_grad()
def predict(text, tokenizer, model, device):
    encoding = tokenizer(
        text,
        truncation=True,
        padding=True,
        max_length=MAX_LENGTH,
        return_tensors="pt",
    )

    encoding = {k: v.to(device) for k, v in encoding.items()}

    outputs = model(**encoding)

    probs = torch.softmax(outputs.logits, dim=1)

    pred = probs.argmax(dim=1).item()

    print(f"\nPrediction: {LABELS[pred]}")
    print(f"Confidence: {probs[0][pred].item() * 100:.2f}%")



if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--text", type=str, required=True)

    args = parser.parse_args()

    tokenizer, model, device = load_model()

    predict(args.text, tokenizer, model, device)
