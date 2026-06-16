import streamlit as st
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

MODEL_DIR = "model"
MAX_LENGTH = 64
LABELS = {0: "FAKE", 1: "REAL"}

st.set_page_config(page_title="Fake News Detector")


@st.cache_resource
def load_model():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)

    model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model.to(device)
    model.eval()

    return tokenizer, model, device


tokenizer, model, device = load_model()

st.title("Fake News Detector")

text = st.text_area("Enter News Text")


@torch.no_grad()
def predict(text):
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

    return LABELS[pred], probs[0][pred].item()


if st.button("Detect"):
    if text.strip():
        label, confidence = predict(text)

        st.success(f"Prediction: {label}")
        st.write(f"Confidence: {confidence * 100:.2f}%")
    else:
        st.warning("Please enter some text.")
