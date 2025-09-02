import pandas as pd
from textblob import TextBlob
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
import joblib
import os

def get_sentiment(text):
    analysis = TextBlob(str(text))
    if analysis.sentiment.polarity > 0.05:
        return "Positive"
    elif analysis.sentiment.polarity < -0.05:
        return "Negative"
    else:
        return "Neutral"

def train_stance_classifier(df, text_col="comment", label_col="stance"):
    X = df[text_col]
    y = df[label_col]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model = Pipeline([
        ("tfidf", TfidfVectorizer(max_features=5000, ngram_range=(1,2))),
        ("clf", LogisticRegression(max_iter=1000))
    ])
    model.fit(X_train, y_train)
    acc = model.score(X_test, y_test)
    print(f"✅ Stance Classifier Accuracy: {acc:.2f}")
    joblib.dump(model, "stance_model.pkl")
    return model

def predict_stance(texts, model_path="stance_model.pkl"):
    model = joblib.load(model_path)
    return model.predict(texts)

if __name__ == "__main__":
    data_path = os.path.join("Data", "sample_mca_feedback_1000.csv")  # 👈 change filename if needed

    # Load CSV or Excel
    if data_path.endswith(".csv"):
        df = pd.read_csv(data_path)
    else:
        df = pd.read_excel(data_path)

    # Check required columns
    if "comment" not in df.columns or "stance" not in df.columns:
        raise ValueError("Dataset must have 'comment' and 'stance' columns")

    # Sentiment
    df["sentiment"] = df["comment"].apply(get_sentiment)

    # Train stance classifier
    model = train_stance_classifier(df)

    # Example prediction
    test_comments = [
        "I fully support this decision.",
        "This will negatively impact our industry.",
        "Could you revise the deadline?"
    ]
    print("Predicted Stance:", predict_stance(test_comments))
    print(df.head())
