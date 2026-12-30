# Smart Spam Message Detection System

A Gradio web application for SMS spam detection using a saved scikit-learn model and TF-IDF vectorizer.

## Repository layout

Keep these files together in the `Spam_Message_Detection` project folder:

```text
Spam_Message_Detection/
├── app.py
├── requirements.txt
├── dataset/
│   └── preprocessed_spam_messages.csv
└── models/
    ├── best_spam_model.pkl
    ├── tfidf_vectorizer.pkl
    └── best_model_name.txt
```

## Run locally

```bash
pip install -r requirements.txt
python app.py
```

The app uses the saved model and vectorizer. It does not retrain the model.

## Important

The text-cleaning function in `app.py` should match the exact preprocessing used when the TF-IDF vectorizer was trained. The Model Performance tab calculates metrics on the provided preprocessed dataset; if that CSV is the same data used for training, the displayed metrics are training-set metrics, not an independent test-set evaluation.
