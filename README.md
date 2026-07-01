# Quote Next-Word Predictor (LSTM / GRU)

A recurrent neural network that predicts the next word in a quote. It is trained
on a dataset of ~3,000 famous quotes in the notebook and served through a
Streamlit web app.

## Project structure

```
.
├── lstm&gru.ipynb      # Preprocessing + training; saves the model to artifacts/
├── app.py              # Streamlit frontend
├── qoute_dataset.csv   # Dataset (quote, Author)
├── requirements.txt
└── artifacts/          # Created by the notebook (model, tokenizer, config) — git-ignored
```

## Setup

```bash
git clone https://github.com/soumyanayak123456789-creator/next_word_predictor.git
cd next_word_predictor

python -m venv venv
# Windows
venv\Scripts\activate
# macOS / Linux
source venv/bin/activate

pip install -r requirements.txt
```

## 1. Train the model

Open `lstm&gru.ipynb` and run all cells. It cleans the quotes, builds n-gram
training samples, trains an LSTM, and saves `model.keras`, `tokenizer.pkl`, and
`config.json` into `artifacts/`.

## 2. Run the app

```bash
streamlit run app.py
```

Enter the start of a quote to get the most likely next words, or switch to
generation mode to extend the text word by word.

## Fixes over the original notebook

- Replaced the ~3.4 GB one-hot target matrix with sparse integer targets
  (`sparse_categorical_crossentropy`).
- Capped the context length so a single very long quote no longer inflates every
  sample and the model size.
- Added the missing training, saving, and inference code.
- Removed the deprecated `input_length` argument.
