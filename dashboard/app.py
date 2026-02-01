import streamlit as st
import re
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

# ---------------------------
# Text cleaning
# ---------------------------
def clean_text(text):
    text = text.lower()
    text = re.sub(r"[^a-z\s]", "", text)
    return text.strip()

# ---------------------------
# Load data & train model
# ---------------------------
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

# ---------------------------
# Streamlit UI
# ---------------------------
st.title("AI-Powered Sentiment Analysis Dashboard")

st.write("Enter a customer review to analyze sentiment:")

user_review = st.text_area("Customer Review")

if st.button("Analyze Sentiment"):
    if user_review.strip() == "":
        st.warning("Please enter a review.")
    else:
        cleaned = clean_text(user_review)
        vector = vectorizer.transform([cleaned])
        prediction = model.predict(vector)[0]

        if prediction == "Positive":
            st.success("Sentiment: Positive 😊")
            st.write("Customers are satisfied with the product/service.")
        elif prediction == "Negative":
            st.error("Sentiment: Negative 😟")
            st.write("Customer sentiment is weak and needs improvement.")
        else:
            st.info("Sentiment: Neutral 😐")
            st.write("Customer sentiment is neutral.")
