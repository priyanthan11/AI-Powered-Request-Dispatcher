# AI-Powered Request Dispatcher

A fine-tuned **DistilBERT** text classifier that automatically routes user instructions to the correct processing pipeline based on intent. Built with PyTorch and Hugging Face Transformers.

---

## Overview

The Request Dispatcher is a lightweight NLP model trained to classify incoming user instructions into distinct categories. It enables intelligent routing in AI pipelines — for example, sending a creative writing request to a generative model and a summarization request to a distillation module.

The model is built on `distilbert-base-uncased` and fine-tuned using a partial freezing strategy (PEFT-style) to keep training fast and efficient.

---

## Features

- **Multi-class intent classification** across 5 categories
- **Class imbalance handling** via weighted cross-entropy loss
- **Partial fine-tuning** — only the final transformer layers and classification head are trained
- **On-the-fly tokenization** using a custom `InstructionDataset`
- **Dynamic padding** with `DataCollatorWithPadding` for efficient batching

---

## Categories

| Label                      | Category          | Description                               |
| -------------------------- | ----------------- | ----------------------------------------- |
| `q_and_a`                  | Question & Answer | General, open, and closed QA              |
| `classification`           | Classification    | Label or categorize input                 |
| `information_distillation` | Info Distillation | Summarization and extraction              |
| `brainstorming`            | Brainstorming     | Ideation and creative suggestions         |
| `creative_writing`         | Creative Writing  | Stories, poems, and other creative output |

> `general_qa`, `open_qa`, `closed_qa` → merged into `q_and_a`  
> `information_extraction`, `summarization` → merged into `information_distillation`

---

## Project Structure

```
.
├── data/
│   └── databricks-dolly_augmented.csv   # Training dataset
├── distilbert-local-base/               # Cached DistilBERT weights
├── dispatcher.py                        # Main training script
└── README.md
```

---

## Installation

```bash
pip install torch transformers scikit-learn pandas numpy
```

---

## Usage

### Train the model

```bash
python dispatcher.py
```

The script will:

1. Load and preprocess the dataset
2. Download (or load) DistilBERT locally
3. Split data into 80/20 train/validation sets
4. Train with weighted loss and partial freezing
5. Evaluate and print final metrics
6. Run inference on a set of test examples

### Run inference

```python
from dispatcher import predict_category

predicted = predict_category(
    model=trained_model,
    tokenizer=bert_tokenizer,
    text="Write a poem about the ocean.",
    device=device,
    id2cat=id2cat
)
print(predicted)  # → "creative_writing"
```

---

## Training Configuration

| Hyperparameter | Value                                      |
| -------------- | ------------------------------------------ |
| Base model     | `distilbert-base-uncased`                  |
| Layers trained | Last 1 transformer layer + classifier head |
| Learning rate  | `1e-5`                                     |
| Epochs         | `15`                                       |
| Batch size     | `32`                                       |
| Loss function  | `CrossEntropyLoss` (weighted)              |
| Optimizer      | `Adam`                                     |

> DistilBERT has **6 transformer layers** in total. Adjust `layers_to_train` to unfreeze more layers for deeper adaptation.

---

## Target Metrics

| Metric                   | Target |
| ------------------------ | ------ |
| Validation Loss          | < 0.7  |
| Validation F1 (weighted) | ≥ 0.8  |

---

## Dataset

Based on the [Databricks Dolly](https://huggingface.co/datasets/databricks/databricks-dolly-15k) dataset (augmented version). Categories are consolidated from the original fine-grained labels to produce a more robust classifier.

---

## Requirements

- Python 3.8+
- PyTorch
- Hugging Face `transformers`
- `scikit-learn`
- `pandas`, `numpy`
