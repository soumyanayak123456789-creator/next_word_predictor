import json
import os
import pickle

import numpy as np
import streamlit as st
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

ARTIFACT_DIR = "artifacts"

st.set_page_config(page_title="Quote Next-Word Predictor", page_icon="✍️", layout="centered")
st.title("✍️ Quote Next-Word Predictor")
st.caption("An LSTM language model trained on a quotes dataset.")

required = ["model.keras", "tokenizer.pkl", "config.json"]
if not all(os.path.exists(os.path.join(ARTIFACT_DIR, f)) for f in required):
    st.error("No trained model found. Run the notebook `lstm&gru.ipynb` first to create the `artifacts/` folder.")
    st.stop()


@st.cache_resource
def load_artifacts():
    model = load_model(os.path.join(ARTIFACT_DIR, "model.keras"))
    with open(os.path.join(ARTIFACT_DIR, "tokenizer.pkl"), "rb") as f:
        tokenizer = pickle.load(f)
    with open(os.path.join(ARTIFACT_DIR, "config.json")) as f:
        config = json.load(f)
    return model, tokenizer, config


model, tokenizer, config = load_artifacts()
max_len = config["max_len"]


def predict_top_k(text, k=5):
    seq = tokenizer.texts_to_sequences([text.lower()])[0]
    if not seq:
        return []
    padded = pad_sequences([seq], maxlen=max_len, padding="pre", truncating="pre")
    probs = model.predict(padded, verbose=0)[0]
    results = []
    for idx in np.argsort(probs)[::-1]:
        word = tokenizer.index_word.get(idx)
        if word and word != "<OOV>":
            results.append((word, float(probs[idx])))
        if len(results) == k:
            break
    return results


def generate(text, n_words=10):
    for _ in range(n_words):
        top = predict_top_k(text, k=1)
        if not top:
            break
        text = f"{text} {top[0][0]}"
    return text


st.sidebar.header("Settings")
mode = st.sidebar.radio("Mode", ["Next word (top-k)", "Generate text"])

text = st.text_input("Enter the start of a quote", value="the only way to")

if mode == "Next word (top-k)":
    k = st.slider("Number of suggestions", 1, 10, 5)
    if st.button("Predict next word"):
        if not text.strip():
            st.warning("Please enter some text.")
        else:
            results = predict_top_k(text, k=k)
            if not results:
                st.warning("None of those words are in the vocabulary. Try different words.")
            else:
                st.subheader("Predictions")
                for word, prob in results:
                    st.write(f"**{word}** — {prob:.2%}")
                    st.progress(min(prob, 1.0))
else:
    n_words = st.slider("Words to generate", 1, 30, 10)
    if st.button("Generate"):
        if not text.strip():
            st.warning("Please enter some text.")
        else:
            st.subheader("Generated text")
            st.write(generate(text, n_words=n_words))
