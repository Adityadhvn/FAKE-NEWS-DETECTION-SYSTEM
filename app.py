import streamlit as st
import joblib
import re
import string


# PAGE CONFIG


st.set_page_config(
    page_title="Fake News Detection System",
    page_icon="📰",
    layout="wide"
)


# LOAD MODELS


article_model = joblib.load("fake_news_model.pkl")
article_vectorizer = joblib.load("vectorizer.pkl")

liar_model = joblib.load("liar2_model.pkl")
liar_vectorizer = joblib.load("liar2_vectorizer.pkl")


# TEXT CLEANING FUNCTION


def clean_text(text):

    text = str(text)

    text = text.lower()

    text = re.sub(r'https?://\S+', '', text)

    text = re.sub(r'www\.\S+', '', text)

    text = re.sub(r'<.*?>+', '', text)

    text = re.sub(
        r'[%s]' % re.escape(string.punctuation),
        ' ',
        text
    )

    text = re.sub(r'\n', ' ', text)

    text = re.sub(r'\w*\d\w*', '', text)

    text = re.sub(r'\s+', ' ', text)

    return text



# PAGE TITLE


center_col = st.columns([1,2,1])[1]

with center_col:

    st.title("Fake News Detection System")
    st.markdown(
    "<h4 style='text-align: center; margin-top: -10px;'>- Aditya Dhawan</h4>",
    unsafe_allow_html=True
)
    st.markdown(
        """
This application contains two machine learning models:

### Model 1 — Article-Level Detection
- Best for long news articles
- Trained on Fake.csv + True.csv dataset

### Model 2 — Claim Verification
- Best for short statements and claims
- Trained on LIAR2 dataset
"""
    )


# TWO COLUMN LAYOUT


left_col, right_col = st.columns(2)


# ===================================
# MODEL 1
# ===================================


with left_col:

    st.header("Fake News Article Detection")

    article_input = st.text_area(
        "Paste a full news article:",
        height=250
    )

    if st.button("Analyze Article"):

        if article_input.strip() == "":

            st.warning("Please enter an article.")

        else:

            cleaned_article = clean_text(article_input)

            vector_article = article_vectorizer.transform(
                [cleaned_article]
            )

            prediction = article_model.predict(
                vector_article
            )[0]

            if prediction == 0:

                st.error("Prediction: Fake News")

            else:

                st.success("Prediction: Real News")


# ===================================
# MODEL 2
# ===================================


with right_col:

    st.header("Real-World Statement Verification")

    claim_input = st.text_input(
        "Enter a short statement or claim:"
    )

    if st.button("Verify Claim"):

        if claim_input.strip() == "":

            st.warning("Please enter a claim.")

        else:

            cleaned_claim = clean_text(claim_input)

            vector_claim = liar_vectorizer.transform(
                [cleaned_claim]
            )

            prediction = liar_model.predict(
                vector_claim
            )[0]

            confidence = liar_model.decision_function(
                vector_claim
            )[0]

            if prediction == 0:

                st.error(
                    f"""
Likely Fake & Misleading

Confidence Score: {confidence:.2f}
"""
                )

            else:

                st.success(
                    f"""
Likely Real

Confidence Score: {confidence:.2f}
"""
                )


# FOOTER


st.markdown("---")

st.markdown(
    """
Built using:
- Streamlit
- Scikit-learn
- TF-IDF Vectorization
- Logistic Regression
"""
)