import streamlit as st
import pickle

# Load trained model and vectorizer
with open("model.pkl", "rb") as f:
    clf = pickle.load(f)

with open("vectorizer.pkl", "rb") as f:
    tfidf = pickle.load(f)

st.title("📝 AI vs Human Essay Classifier")

user_input = st.text_area("Paste your essay here:")

if st.button("Classify"):
    if user_input.strip():
        X = tfidf.transform([user_input])
        prediction = clf.predict(X)[0]
        label = "🤖 AI-generated" if prediction == 1 else "👤 Human-written"
        st.success(f"Result: {label}")
    else:
        st.warning("Please enter some text!")
