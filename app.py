import streamlit as st
import pickle
import string
import nltk

from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import WordNetLemmatizer

# Download required NLTK resources
nltk.download('punkt')
nltk.download('stopwords')
nltk.download('wordnet')

# Initialize objects
lemmatizer = WordNetLemmatizer()
stop_words = set(stopwords.words('english'))

# Text preprocessing function
def transform_text(text):
    text = text.lower()

    # Remove punctuation
    text = text.translate(str.maketrans('', '', string.punctuation))

    # Tokenize
    tokens = word_tokenize(text)

    # Remove stopwords
    tokens = [word for word in tokens if word not in stop_words]

    # Lemmatize
    tokens = [lemmatizer.lemmatize(word) for word in tokens]

    return " ".join(tokens)

# Load model and vectorizer
try:
    tfidf = pickle.load(open('vectorization.pkl', 'rb'))
    model = pickle.load(open('model.pkl', 'rb'))
except FileNotFoundError:
    st.error("Error: Model or Vectorizer file not found.")
    st.stop()

# Streamlit UI
st.title("📧 Email/SMS Spam Classifier")

input_msg = st.text_area("Enter the message")

if st.button("Predict"):

    if input_msg.strip() == "":
        st.warning("Please enter a message to classify.")

    else:
        transformed_msg = transform_text(input_msg)
        vector_input = tfidf.transform([transformed_msg])
        prediction = model.predict(vector_input)[0]

        if prediction == 1:
            st.error("🚨 The message is classified as SPAM.")
        else: 
            st.success("✅ The message is classified as NOT SPAM.")   