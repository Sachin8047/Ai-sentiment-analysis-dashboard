from flask import Flask, request, jsonify
import re
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

# ----------------------------------
# Create Flask app
# ----------------------------------
app = Flask(__name__)

# ----------------------------------
# Text cleaning function
# ----------------------------------
def clean_text(text):
    text = text.lower()
    text = re.sub(r"[^a-z\s]", "", text)
    return text.strip()

# ----------------------------------
# Load data and train model (ONCE)
# ----------------------------------
reviews = pd.read_csv("data/raw/reviews_data.csv")

reviews["clean_review"] = reviews["review_text"].apply(clean_text)

def get_sentiment(rating):
    if rating >= 4:
        return "Positive"
    elif rating == 3:
        return "Neutral"
    else:
        return "Negative"

reviews["sentiment"] = reviews["rating"].apply(get_sentiment)

vectorizer = TfidfVectorizer(stop_words="english", max_features=100)
X = vectorizer.fit_transform(reviews["clean_review"])
y = reviews["sentiment"]

model = LogisticRegression()
model.fit(X, y)

# ----------------------------------
# Home route
# ----------------------------------
@app.route("/")
def home():
    return "Sentiment Analysis API is running!"

# ----------------------------------
# Predict route
# ----------------------------------
@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()

    if data is None or "review" not in data:
        return jsonify({"error": "Please provide review text"}), 400

    review_text = data["review"]
    cleaned = clean_text(review_text)

    vector = vectorizer.transform([cleaned])
    prediction = model.predict(vector)[0]

    if prediction == "Positive":
        message = "Customer sentiment is positive."
    elif prediction == "Negative":
        message = "Customer sentiment is weak and needs improvement."
    else:
        message = "Customer sentiment is neutral."

    return jsonify({
        "review": review_text,
        "sentiment": prediction,
        "message": message
    })

# ----------------------------------
# Run Flask app (ALWAYS LAST)
# ----------------------------------
if __name__ == "__main__":
    app.run(debug=True)
