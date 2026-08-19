# Spam Email Detection - End-to-End NLP Project

An end-to-end NLP and deep learning project that classifies emails as **Spam** or **Ham (Not Spam)**.

## Models

### Classical ML
- TF-IDF + Multinomial Naive Bayes
- TF-IDF + Logistic Regression
- TF-IDF + Linear SVM

### Deep Learning
- Tokenization
- Embedding
- Bidirectional LSTM
- Dense classification layers

## Project Structure

```text
Spam_Email_Detection/
├── app.py
├── train_model.py
├── requirements.txt
├── README.md
├── data/
│   └── spam_ham_dataset.csv
├── models/
└── notebooks/
    └── spam_mail_detection.ipynb
```

## Dataset

Place your existing `spam_ham_dataset.csv` inside:

```text
data/spam_ham_dataset.csv
```

The dataset is expected to contain at least these columns:

- `label` — `ham` or `spam`
- `text` — email content

The notebook you provided contains 5,171 records and uses the `label` and `text` fields.

## Installation

Create and activate a virtual environment:

```bash
python -m venv venv
```

Windows:

```bash
venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Train the model

```bash
python train_model.py
```

This creates:

```text
models/
├── spam_bilstm.keras
├── tokenizer.json
├── config.json
├── classical_models.pkl
├── model_comparison.csv
├── confusion_matrix.png
├── training_accuracy.png
├── training_loss.png
├── class_distribution.png
└── word_count_distribution.png
```

## Run the Streamlit application

After training:

```bash
streamlit run app.py
```

Open the local URL shown by Streamlit, usually:

```text
http://localhost:8501
```

## Important TensorFlow Windows note

If TensorFlow prints a warning saying GPU support is not available on native Windows, it is normally a warning rather than a model error. The project can run on CPU.

## Key ML practices used

- Duplicate removal
- Stratified train/test split
- Text normalization
- URL/email normalization
- TF-IDF baselines
- Class weights for training
- Early stopping
- Learning-rate reduction
- Precision, recall, F1 and ROC-AUC
- Confusion matrix
- Training/validation curves
- Saved model and tokenizer
- Streamlit inference application

## Summary

**Problem:** Detect spam emails automatically.

**Approach:** Clean email text, create classical ML baselines using TF-IDF, then train a BiLSTM model to capture sequential language patterns.

**Evaluation:** Compare models using accuracy, precision, recall, F1-score and ROC-AUC rather than relying only on accuracy.

**Deployment:** Save the trained BiLSTM model and tokenizer and expose predictions through a Streamlit application.
