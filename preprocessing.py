import re
import spacy
from spacy.cli import download

# Try loading spaCy model, auto-download if not installed
try:
    nlp = spacy.load("en_core_web_sm")
except OSError:
    print("⚠️ spaCy model 'en_core_web_sm' not found. Downloading now...")
    download("en_core_web_sm")
    nlp = spacy.load("en_core_web_sm")

def clean_text(text):
    # remove HTML tags
    text = re.sub(r'<.*?>', '', text)
    # remove URLs
    text = re.sub(r'http\S+|www.\S+', '', text)
    # remove extra emojis (keep sarcasm/emphasis ones like 😂🙄)
    text = re.sub(r'[^\w\s.,!?😂🙄]', '', text)
    # remove extra spaces
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def preprocess(text):
    text = clean_text(text)
    doc = nlp(text)
    tokens = [token.lemma_.lower() for token in doc if not token.is_stop and token.is_alpha]
    return " ".join(tokens)

if __name__ == "__main__":
    sample = "The draft law is very useful 😂 but needs <b>clarity</b>! Visit http://example.com"
    print("Original:", sample)
    print("Processed:", preprocess(sample))
