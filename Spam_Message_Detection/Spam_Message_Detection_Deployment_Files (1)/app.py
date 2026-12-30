import os
import re
import csv
import tempfile
from datetime import datetime

import gradio as gr
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report, confusion_matrix
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "models")
DATASET_PATH = os.path.join(BASE_DIR, "dataset", "preprocessed_spam_messages.csv")

MODEL_PATH = os.path.join(MODEL_DIR, "best_spam_model.pkl")
VECTORIZER_PATH = os.path.join(MODEL_DIR, "tfidf_vectorizer.pkl")
MODEL_NAME_PATH = os.path.join(MODEL_DIR, "best_model_name.txt")

# Load the trained model and TF-IDF vectorizer saved from Colab.
if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"Model file not found: {MODEL_PATH}")
if not os.path.exists(VECTORIZER_PATH):
    raise FileNotFoundError(f"Vectorizer file not found: {VECTORIZER_PATH}")

best_model = joblib.load(MODEL_PATH)
tfidf = joblib.load(VECTORIZER_PATH)

if os.path.exists(MODEL_NAME_PATH):
    with open(MODEL_NAME_PATH, "r", encoding="utf-8") as f:
        best_model_name = f.read().strip()
else:
    best_model_name = type(best_model).__name__

# Prefer NLTK stopwords, with a local scikit-learn fallback.
try:
    from nltk.corpus import stopwords
    try:
        STOP_WORDS = set(stopwords.words("english"))
    except LookupError:
        import nltk
        nltk.download("stopwords", quiet=True)
        STOP_WORDS = set(stopwords.words("english"))
except Exception:
    STOP_WORDS = set(ENGLISH_STOP_WORDS)

def clean_text(text):
    """Keep this preprocessing consistent with the preprocessing used during training."""
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    tokens = [word for word in text.split() if word not in STOP_WORDS]
    return " ".join(tokens)

def model_prediction(message):
    cleaned = clean_text(message)
    features = tfidf.transform([cleaned])
    prediction = best_model.predict(features)[0]
    label = str(prediction).lower()
    # Supports common encodings: ham/spam, 0/1, and benign/spam.
    is_spam = label in {"spam", "1", "true", "yes"}
    result = "SPAM" if is_spam else "HAM (NOT SPAM)"

    probability = None
    if hasattr(best_model, "predict_proba"):
        try:
            probs = best_model.predict_proba(features)[0]
            classes = [str(c).lower() for c in best_model.classes_]
            spam_indices = [i for i, c in enumerate(classes) if c in {"spam", "1", "true", "yes"}]
            if spam_indices:
                probability = float(probs[spam_indices[0]])
            elif len(probs) == 2:
                probability = float(probs[1])
        except Exception:
            probability = None
    elif hasattr(best_model, "decision_function"):
        try:
            score = float(np.ravel(best_model.decision_function(features))[0])
            probability = float(1 / (1 + np.exp(-np.clip(score, -30, 30))))
            classes = [str(c).lower() for c in getattr(best_model, "classes_", [])]
            if len(classes) == 2 and classes[1] in {"ham", "0", "false", "no"}:
                probability = 1 - probability
        except Exception:
            probability = None

    return result, probability, cleaned

history = []

def single_detection(message):
    if not message or not message.strip():
        return "Please enter a message.", "—", "—"
    result, probability, cleaned = model_prediction(message)
    probability_text = f"{probability * 100:.2f}%" if probability is not None else "Not available for this model"
    history.append({
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "message": message,
        "prediction": result,
        "spam_probability": probability_text
    })
    return result, probability_text, cleaned

def bulk_detection(messages):
    if not messages or not messages.strip():
        return pd.DataFrame(columns=["Message", "Prediction", "Spam Probability"])
    rows = []
    for message in messages.splitlines():
        message = message.strip()
        if message:
            result, probability, _ = model_prediction(message)
            p = f"{probability * 100:.2f}%" if probability is not None else "N/A"
            rows.append({"Message": message, "Prediction": result, "Spam Probability": p})
            history.append({
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "message": message,
                "prediction": result,
                "spam_probability": p
            })
    return pd.DataFrame(rows)

def csv_detection(file):
    if file is None:
        return pd.DataFrame(), None, "Please upload a CSV file."
    try:
        df = pd.read_csv(file.name)
        # Prefer common message column names; otherwise use the first text-like column.
        candidates = ["message", "text", "sms", "v2", "Message", "Text"]
        message_col = next((c for c in candidates if c in df.columns), None)
        if message_col is None:
            object_cols = list(df.select_dtypes(include=["object"]).columns)
            if not object_cols:
                return pd.DataFrame(), None, "No text column found in the CSV."
            message_col = object_cols[-1]
        results = []
        for value in df[message_col].fillna("").astype(str):
            result, probability, _ = model_prediction(value)
            p = f"{probability * 100:.2f}%" if probability is not None else "N/A"
            results.append((result, p))
            history.append({
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "message": value,
                "prediction": result,
                "spam_probability": p
            })
        df["Prediction"] = [x[0] for x in results]
        df["Spam Probability"] = [x[1] for x in results]
        out = tempfile.NamedTemporaryFile(delete=False, suffix=".csv")
        df.to_csv(out.name, index=False)
        return df, out.name, f"Processed {len(df)} messages using column: {message_col}"
    except Exception as e:
        return pd.DataFrame(), None, f"Could not process CSV: {e}"

def message_analysis(message):
    if not message or not message.strip():
        return "Enter a message to analyze."
    words = re.findall(r"\b\w+\b", message)
    chars = len(message)
    links = len(re.findall(r"https?://|www\.", message.lower()))
    numbers = len(re.findall(r"\d", message))
    upper = sum(1 for c in message if c.isupper())
    result, probability, cleaned = model_prediction(message)
    return (
        f"**Prediction:** {result}\n\n"
        f"**Characters:** {chars}  \n"
        f"**Words:** {len(words)}  \n"
        f"**Links detected:** {links}  \n"
        f"**Digits:** {numbers}  \n"
        f"**Uppercase letters:** {upper}  \n"
        f"**Cleaned text:** {cleaned or '(empty after cleaning)'}"
    )

SPAM_KEYWORDS = [
    "free", "win", "winner", "prize", "claim", "urgent", "cash",
    "offer", "congratulations", "credit", "loan", "call now",
    "txt", "selected", "reward", "click", "limited"
]

def keyword_detection(message):
    if not message or not message.strip():
        return "Enter a message to check keywords."
    lower = message.lower()
    found = [word for word in SPAM_KEYWORDS if word in lower]
    if found:
        return "Potential spam keywords found: " + ", ".join(found)
    return "No keywords from the built-in watchlist were found."

def get_history():
    return pd.DataFrame(history, columns=["timestamp", "message", "prediction", "spam_probability"])

def statistics_dashboard():
    if not history:
        return "No detection history yet. Run a prediction first."
    df = get_history()
    total = len(df)
    spam = int((df["prediction"] == "SPAM").sum())
    ham = total - spam
    return (
        f"**Total messages checked:** {total}\n\n"
        f"**Spam:** {spam}\n\n"
        f"**Ham (not spam):** {ham}\n\n"
        f"**Spam share:** {(spam / total) * 100:.2f}%"
    )

def download_history():
    if not history:
        return None
    out = tempfile.NamedTemporaryFile(delete=False, suffix=".csv")
    get_history().to_csv(out.name, index=False)
    return out.name

def model_performance():
    if not os.path.exists(DATASET_PATH):
        return "Performance dataset not found. Expected: dataset/preprocessed_spam_messages.csv"
    try:
        df = pd.read_csv(DATASET_PATH)
        label_candidates = ["label", "category", "target", "v1", "Label"]
        text_candidates = ["message", "text", "sms", "v2", "Message", "Text"]
        label_col = next((c for c in label_candidates if c in df.columns), None)
        text_col = next((c for c in text_candidates if c in df.columns), None)
        if label_col is None or text_col is None:
            return f"Could not identify text/label columns. Found columns: {', '.join(map(str, df.columns))}"
        y_true = df[label_col].astype(str).str.lower().map(
            lambda x: 1 if x in {"spam", "1", "true", "yes"} else 0
        )
        X = tfidf.transform(df[text_col].fillna("").astype(str).map(clean_text))
        y_pred_raw = best_model.predict(X)
        y_pred = pd.Series(y_pred_raw).astype(str).str.lower().map(
            lambda x: 1 if x in {"spam", "1", "true", "yes"} else 0
        )
        if len(y_true) != len(y_pred):
            return "Could not calculate metrics: dataset and model outputs differ in length."
        report = classification_report(y_true, y_pred, target_names=["Ham", "Spam"], zero_division=0)
        cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
        return (
            f"**Model:** {best_model_name}\n\n"
            f"**Accuracy:** {accuracy_score(y_true, y_pred):.4f}\n\n"
            f"**Precision:** {precision_score(y_true, y_pred, zero_division=0):.4f}\n\n"
            f"**Recall:** {recall_score(y_true, y_pred, zero_division=0):.4f}\n\n"
            f"**F1 Score:** {f1_score(y_true, y_pred, zero_division=0):.4f}\n\n"
            f"**Classification Report:**\n```\n{report}\n```\n"
            f"**Confusion Matrix [Ham, Spam]:**\n```\n{cm}\n```"
        )
    except Exception as e:
        return f"Performance calculation failed: {e}"

with gr.Blocks(title="Smart Spam Message Detection System", theme=gr.themes.Soft()) as demo:
    gr.Markdown("# Smart Spam Message Detection System")
    gr.Markdown(f"Trained model: **{best_model_name}** | Enter SMS text to detect spam messages.")

    with gr.Tab("1. Single Message Detection"):
        single_input = gr.Textbox(label="Enter a message", lines=4, placeholder="Type or paste an SMS message...")
        single_button = gr.Button("Detect Message", variant="primary")
        single_output = gr.Textbox(label="Prediction")
        probability_output = gr.Textbox(label="Spam Probability")
        cleaned_output = gr.Textbox(label="Preprocessed Message")
        single_button.click(single_detection, single_input, [single_output, probability_output, cleaned_output])

    with gr.Tab("2. Bulk Message Detection"):
        bulk_input = gr.Textbox(label="Enter multiple messages (one per line)", lines=8)
        bulk_button = gr.Button("Detect All", variant="primary")
        bulk_output = gr.Dataframe(label="Bulk Detection Results")
        bulk_button.click(bulk_detection, bulk_input, bulk_output)

    with gr.Tab("3. Spam Probability"):
        prob_input = gr.Textbox(label="Enter a message", lines=3)
        prob_button = gr.Button("Calculate Spam Probability", variant="primary")
        prob_output = gr.Textbox(label="Spam Probability")
        def probability_only(message):
            if not message or not message.strip():
                return "Enter a message."
            _, p, _ = model_prediction(message)
            return f"{p * 100:.2f}%" if p is not None else "Probability is not supported by this model."
        prob_button.click(probability_only, prob_input, prob_output)

    with gr.Tab("4. CSV Upload & Detection"):
        csv_input = gr.File(label="Upload CSV", file_types=[".csv"])
        csv_button = gr.Button("Process CSV", variant="primary")
        csv_output = gr.Dataframe(label="CSV Detection Results")
        csv_download = gr.File(label="Download processed CSV")
        csv_status = gr.Markdown()
        csv_button.click(csv_detection, csv_input, [csv_output, csv_download, csv_status])

    with gr.Tab("5. Message Analysis"):
        analysis_input = gr.Textbox(label="Enter a message", lines=4)
        analysis_button = gr.Button("Analyze Message")
        analysis_output = gr.Markdown()
        analysis_button.click(message_analysis, analysis_input, analysis_output)

    with gr.Tab("6. Spam Keyword Detection"):
        keyword_input = gr.Textbox(label="Enter a message", lines=3)
        keyword_button = gr.Button("Check Spam Keywords")
        keyword_output = gr.Textbox(label="Keyword Analysis")
        keyword_button.click(keyword_detection, keyword_input, keyword_output)

    with gr.Tab("7. Detection History"):
        history_button = gr.Button("Refresh History")
        history_output = gr.Dataframe(label="Current session history")
        history_button.click(get_history, outputs=history_output)

    with gr.Tab("8. Statistics Dashboard"):
        stats_button = gr.Button("Refresh Statistics")
        stats_output = gr.Markdown()
        stats_button.click(statistics_dashboard, outputs=stats_output)

    with gr.Tab("9. Download Results"):
        download_button = gr.Button("Prepare History CSV")
        download_output = gr.File(label="Download detection history")
        download_button.click(download_history, outputs=download_output)

    with gr.Tab("10. Model Performance"):
        performance_button = gr.Button("Calculate Model Performance")
        performance_output = gr.Markdown()
        performance_button.click(model_performance, outputs=performance_output)

if __name__ == "__main__":
    port = int(os.environ.get("PORT", "7860"))
    demo.launch(server_name="0.0.0.0", server_port=port, share=False)
