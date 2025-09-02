from textblob import TextBlob
from wordcloud import WordCloud
import matplotlib.pyplot as plt
from sumy.parsers.plaintext import PlaintextParser
from sumy.nlp.tokenizers import Tokenizer
from sumy.summarizers.lex_rank import LexRankSummarizer
import nltk

# Ensure NLTK data is available
try:
    nltk.data.find("tokenizers/punkt")
    nltk.data.find("tokenizers/punkt_tab")
except LookupError:
    nltk.download("punkt")
    nltk.download("punkt_tab")

def analyze_sentiment(comment: str) -> str:
    polarity = TextBlob(comment).sentiment.polarity
    if polarity > 0:
        return f"Positive ({polarity:.2f})"
    elif polarity < 0:
        return f"Negative ({polarity:.2f})"
    else:
        return f"Neutral ({polarity:.2f})"

def generate_summary(text: str, sentence_count: int = 2) -> str:
    parser = PlaintextParser.from_string(text, Tokenizer("english"))
    summarizer = LexRankSummarizer()
    summary = summarizer(parser.document, sentence_count)
    return " ".join(str(sentence) for sentence in summary)

def create_wordcloud(text: str):
    wc = WordCloud(width=600, height=400, background_color="white").generate(text)
    plt.imshow(wc, interpolation="bilinear")
    plt.axis("off")
    plt.show()

if __name__ == "__main__":
    comments = [
        "The draft law is very useful but needs better clarity on compliance deadlines.",
        "This amendment will hurt small businesses. Please reconsider!",
        "Good initiative, but the penalties seem too harsh.",
        "Neutral opinion: I think the law will balance both sides fairly."
    ]

    print("\n--- Sentiment Analysis ---")
    for c in comments:
        print(f"{c}\n → {analyze_sentiment(c)}\n")

    print("\n--- Summary of All Comments ---")
    all_text = " ".join(comments)
    print(generate_summary(all_text, sentence_count=2))

    print("\n--- Word Cloud ---")
    create_wordcloud(all_text)
