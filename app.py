import json
import re
from pathlib import Path

import numpy as np
import streamlit as st
import tensorflow as tf
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.preprocessing.text import tokenizer_from_json

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"

MODEL_PATH = MODEL_DIR / "spam_bilstm.keras"
TOKENIZER_PATH = MODEL_DIR / "tokenizer.json"
CONFIG_PATH = MODEL_DIR / "config.json"


def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"https?://\S+|www\.\S+", " URL ", text)
    text = re.sub(r"\S+@\S+", " EMAIL ", text)
    text = re.sub(r"\b\d{5,}\b", " NUMBER ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


@st.cache_resource
def load_artifacts():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "Trained model not found. Run `python train_model.py` first."
        )

    if not TOKENIZER_PATH.exists():
        raise FileNotFoundError(
            "Tokenizer not found. Run `python train_model.py` first."
        )

    model = tf.keras.models.load_model(MODEL_PATH)

    tokenizer_text = TOKENIZER_PATH.read_text(encoding="utf-8")
    tokenizer = tokenizer_from_json(tokenizer_text)

    config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))

    return model, tokenizer, config


st.set_page_config(
    page_title="Spam Email Detector",
    page_icon="📧",
    layout="centered"
)

st.title("📧 Spam Email Detector")
st.write(
    "Enter an email message and the trained BiLSTM model will classify it "
    "as **Spam** or **Ham**."
)

try:
    model, tokenizer, config = load_artifacts()

    email = st.text_area(
        "Enter email text",
        height=250,
        placeholder=(
            "Example: Congratulations! You have won a prize. "
            "Click here to claim your reward..."
        )
    )

    if st.button("Analyze Email", type="primary"):
        if not email.strip():
            st.warning("Please enter an email message.")
        else:
            cleaned = clean_text(email)
            sequence = tokenizer.texts_to_sequences([cleaned])

            padded = pad_sequences(
                sequence,
                maxlen=config["max_len"],
                padding="post",
                truncating="post"
            )

            probability = float(model.predict(padded, verbose=0)[0][0])
            threshold = config.get("threshold", 0.50)

            if probability >= threshold:
                label = "SPAM"
                confidence = probability
                st.error(f"🚨 Prediction: {label}")
            else:
                label = "HAM (NOT SPAM)"
                confidence = 1 - probability
                st.success(f"✅ Prediction: {label}")

            st.metric("Confidence", f"{confidence * 100:.2f}%")

            with st.expander("Processed text"):
                st.write(cleaned)

except Exception as e:
    st.error(str(e))
    st.info(
        "Make sure you have trained the model first by running: "
        "`python train_model.py`"
    )
