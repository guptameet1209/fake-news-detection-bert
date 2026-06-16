# 🔍 Fake News Detector — BERT + HuggingFace

An end-to-end **NLP project** that fine-tunes `bert-base-uncased` for **binary fake-news classification** and serves predictions via a Streamlit web app.

---

## ✨ Features

| Area | Details |
|---|---|
| **Model** | `bert-base-uncased` fine-tuned via HuggingFace Transformers |
| **Backend** | PyTorch |
| **Dataset** | [Kaggle — Fake and Real News](https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset) |
| **Metrics** | Accuracy · Precision · Recall · F1-score |
| **App** | Streamlit — paste any news text → instant FAKE / REAL verdict |
| **Inference** | CLI (`predict.py`) + web app (`app.py`) |

---

## 📁 Project Structure

```
fake-news-detector/
│
├── train.py            ← Fine-tune BERT; saves model to ./model/
├── predict.py          ← CLI inference (single text or CSV batch)
├── app.py              ← Streamlit web application
├── requirements.txt    ← Python dependencies
│
├── data/               ← Place dataset CSVs here
│   ├── True.csv
│   └── Fake.csv
│
├── model/              ← Created by train.py; stores fine-tuned weights
│   ├── config.json
│   ├── pytorch_model.bin
│   ├── tokenizer_config.json
│   └── vocab.txt
│
└── utils/
    ├── __init__.py
    └── helpers.py      ← Shared preprocessing & utility functions
```

---

## 🚀 Quick Start

### 1 — Clone & install dependencies

```bash
git clone <your-repo-url>
cd fake-news-detector
pip install -r requirements.txt
```

### 2 — Download the dataset

1. Go to [https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset](https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset)
2. Download and unzip into the `data/` folder:

```
data/
├── True.csv
└── Fake.csv
```

### 3 — Train the model

```bash
python train.py
```

Expected output:
```
🖥️   Using device : cuda
📂  Loading dataset …
   Total samples : 44,898
🔧  Preprocessing text …
🤗  Loading tokenizer : bert-base-uncased
🚀  Fine-tuning for 3 epoch(s) …

── Epoch 1/3 ──────────────────────
   Train  loss=0.1823  acc=0.9321
   Val    loss=0.0741  acc=0.9784  prec=0.9785  rec=0.9784  f1=0.9784
   ✅  Model saved to 'model' (val F1=0.9784)
...
TEST SET RESULTS
  Accuracy  : 0.9851
  F1-score  : 0.9851
```

> ⏱️ Training takes ~15–30 min on a GPU, or 2–4 hours on CPU.  
> Reduce `max_samples` in `CONFIG` to speed up experimentation.

### 4 — Run the web app

```bash
streamlit run app.py
```

Then open [http://localhost:8501](http://localhost:8501) in your browser.

### 5 — CLI Inference

```bash
# Single headline
python predict.py --text "Scientists discover miracle cure suppressed by government"

# Batch CSV
python predict.py --file data/sample_news.csv --output results.csv
```

---

## 🧠 How It Works

```
Raw Text
   │
   ▼
Preprocessing (lowercase, clean whitespace)
   │
   ▼
BertTokenizer (WordPiece, max 256 tokens)
   │   input_ids  +  attention_mask
   ▼
bert-base-uncased (12 layers, 768 hidden, 110M params)
   │   [CLS] token embedding
   ▼
Linear Classifier  (768 → 2)
   │   logits
   ▼
Softmax → FAKE probability | REAL probability
```

**Training details:**
- Optimizer: `AdamW` (lr = 2e-5, weight decay = 0.01)
- Scheduler: Linear warm-up (10% of steps) → linear decay
- Loss: Cross-entropy
- Epochs: 3 (sufficient for BERT fine-tuning)
- Gradient clipping: norm ≤ 1.0

---

## 📊 Expected Results

| Metric | Score |
|--------|-------|
| Accuracy | ~98–99 % |
| Precision | ~98–99 % |
| Recall | ~98–99 % |
| F1-score | ~98–99 % |

> Results may vary slightly based on random seed and hardware.

---

## ⚙️ Configuration

All hyperparameters live in the `CONFIG` dict at the top of `train.py`:

```python
CONFIG = {
    "max_samples":  10_000,   # None = full dataset
    "max_length":   256,      # token truncation length
    "batch_size":   16,
    "epochs":       3,
    "learning_rate": 2e-5,
}
```

---

## 🔧 Tech Stack

- **Python 3.10+**
- **PyTorch** — tensor operations, autograd, GPU support
- **HuggingFace Transformers** — BERT tokenizer + model
- **scikit-learn** — evaluation metrics, train/test split
- **pandas / numpy** — data manipulation
- **Streamlit** — web interface

---

## 💡 Interview Talking Points

1. **Why BERT?** BERT is bidirectional — it reads context from both left and right, making it powerful for semantic tasks like fake-news detection.
2. **Fine-tuning vs. training from scratch** — We reuse 110M pre-trained parameters and only update them slightly (2e-5 lr) on domain-specific data.
3. **[CLS] token** — BERT prepends a special `[CLS]` token; its final hidden state is used as the sentence representation for classification.
4. **Tokenization** — WordPiece tokenizer handles OOV words by splitting them into sub-word units.
5. **AdamW** — Decoupled weight decay prevents the optimizer from regularising the bias/LayerNorm terms inappropriately.
6. **Gradient clipping** — Prevents exploding gradients during fine-tuning of deep models.

---

## 📄 License

MIT — feel free to use for learning and interviews.
