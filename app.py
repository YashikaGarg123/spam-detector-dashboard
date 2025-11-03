
# import os
# import joblib
# import pandas as pd
# import streamlit as st
# import string
# import nltk
# from nltk.corpus import stopwords, wordnet
# from nltk.tokenize import word_tokenize
# from nltk import pos_tag
# from nltk.stem import WordNetLemmatizer
# import plotly.graph_objects as go

# # --- NLTK setup ---
# try:
#     nltk.data.find('tokenizers/punkt')
# except LookupError:
#     nltk.download('punkt')
# try:
#     nltk.data.find('corpora/stopwords')
# except LookupError:
#     nltk.download('stopwords')
# try:
#     nltk.data.find('corpora/wordnet')
# except LookupError:
#     nltk.download('wordnet')
# try:
#     nltk.data.find('taggers/averaged_perceptron_tagger')
# except LookupError:
#     nltk.download('averaged_perceptron_tagger')

# # --- Paths ---
# MODEL_PATH = "models/spam_model.joblib"
# DATA_PATH = r"C:\Users\yashi\spam-dashboard\data\Cleaned_Data.csv"

# # --- Streamlit Page Settings ---
# st.set_page_config(page_title="📩 Spam Detector Dashboard", layout="wide")

# # --- Custom CSS ---
# st.markdown("""
# <style>
#     /* Sidebar styling */
#     [data-testid="stSidebar"] {
#         background: linear-gradient(135deg, #667eea, #764ba2, #6B8DD6, #8E37D7);
#         background-size: 400% 400%;
#         animation: gradientFlow 10s ease infinite;
#         color: white;
#     }

#     @keyframes gradientFlow {
#         0% {background-position: 0% 50%;}
#         50% {background-position: 100% 50%;}
#         100% {background-position: 0% 50%;}
#     }

#     [data-testid="stSidebar"] h2 {
#         color: #fff;
#         text-align: center;
#         font-size: 1.7rem;
#         text-shadow: 2px 2px 8px rgba(255,255,255,0.3);
#         margin-top: 1rem;
#     }

#     [data-testid="stSidebar"] .css-1v3fvcr p, 
#     [data-testid="stSidebar"] .css-1adrfps p {
#         color: #f0f0f0;
#         font-size: 0.95rem;
#         text-align: center;
#     }

#     /* Sidebar buttons hover glow */
#     [data-testid="stSidebar"] button:hover {
#         box-shadow: 0 0 15px rgba(255,255,255,0.4);
#         transform: scale(1.05);
#         transition: all 0.3s ease;
#     }

#     /* Main Page Styling */
#     .main {
#         background: #f7f9fc;
#         padding: 2rem;
#     }

#     .stTextArea textarea {
#         border-radius: 12px;
#         border: 2px solid #4b6cb7;
#         background-color: #f0f4ff;
#     }

#     .stButton>button {
#         background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
#         color: white;
#         border-radius: 8px;
#         padding: 0.6rem 1rem;
#         border: none;
#         font-weight: 600;
#         transition: all 0.3s ease;
#     }
#     .stButton>button:hover {
#         box-shadow: 0 0 12px rgba(118,75,162,0.6);
#         transform: scale(1.03);
#     }

#     .result-box {
#         background: #fff;
#         padding: 1rem 1.5rem;
#         border-radius: 12px;
#         box-shadow: 0 4px 12px rgba(0,0,0,0.1);
#         text-align: center;
#     }
# </style>
# """, unsafe_allow_html=True)

# # --- Text Preprocessing ---
# def get_wordnet_pos(treebank_tag):
#     if treebank_tag.startswith('J'):
#         return wordnet.ADJ
#     elif treebank_tag.startswith('V'):
#         return wordnet.VERB
#     elif treebank_tag.startswith('N'):
#         return wordnet.NOUN
#     elif treebank_tag.startswith('R'):
#         return wordnet.ADV
#     else:
#         return wordnet.NOUN

# def preprocess_text(text):
#     lemmatizer = WordNetLemmatizer()
#     text = str(text).lower()
#     text = text.translate(str.maketrans('', '', string.punctuation))
#     tokens = word_tokenize(text)
#     tagged = pos_tag(tokens)
#     stop_words = set(stopwords.words('english'))
#     lemmatized = [
#         lemmatizer.lemmatize(word, get_wordnet_pos(tag))
#         for word, tag in tagged if word.lower() not in stop_words
#     ]
#     return " ".join(lemmatized)

# # --- Data + Model Loaders ---
# @st.cache_data(ttl=600)
# def load_data(path=DATA_PATH):
#     if not os.path.exists(path):
#         return pd.DataFrame(columns=['Label', 'Email', 'Processed'])
#     return pd.read_csv(path, encoding='latin-1')

# @st.cache_resource(ttl=600)
# def load_model(path=MODEL_PATH):
#     if os.path.exists(path):
#         return joblib.load(path)
#     return None

# df = load_data()
# model = load_model()

# # --- Sidebar ---
# st.sidebar.title("⚡ Spam Detector")
# st.sidebar.markdown("""
# <p style='text-align:center;font-size:15px'>
# Welcome to your interactive <b>Spam Email Detection Dashboard</b>.<br>
# Detect spam instantly with AI ⚙️
# </p>
# """, unsafe_allow_html=True)
# st.sidebar.markdown("---")
# st.sidebar.info("🚀 Paste email text → Predict")

# # --- Main content ---
# st.title("📩 Spam Email Detector Dashboard")

# st.subheader("🔮 Check an email for spam")

# input_text = st.text_area("✉️ Paste email content below:", height=200)
# predict_btn = st.button("🚀 Analyze Email")

# if predict_btn:
#     if not input_text.strip():
#         st.warning("Please paste some email text first.")
#     elif model is None:
#         st.error("⚠️ Model not found. Please train or upload a model.")
#     else:
#         proc = preprocess_text(input_text)
#         probs = model.predict_proba([proc])[0]
#         pred = model.predict([proc])[0]

#         spam_prob = round(probs[1] * 100, 2)
#         ham_prob = round(probs[0] * 100, 2)
#         label = "🔴 Spam" if pred == 1 else "🟢 Ham (Not Spam)"

#         st.markdown("### Prediction Result")
#         st.markdown(f"<div class='result-box'><h3>{label}</h3><p>Confidence Level</p></div>", unsafe_allow_html=True)

#         # Confidence bar chart
#         fig = go.Figure(go.Bar(
#             x=['Ham', 'Spam'],
#             y=[ham_prob, spam_prob],
#             text=[f'{ham_prob}%', f'{spam_prob}%'],
#             textposition='auto',
#             marker_color=['#4CAF50', '#FF4C4C']
#         ))
#         fig.update_layout(title="Prediction Confidence", yaxis_title="Percentage", xaxis_title="Category")
#         st.plotly_chart(fig, use_container_width=True)
import streamlit as st
import pandas as pd
import joblib
import nltk
import re
import plotly.express as px
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

# Ensure NLTK punkt tokenizer is available
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

# Load model and vectorizer
try:
    model = joblib.load("spam_model.pkl")
    vectorizer = joblib.load("vectorizer.pkl")
except:
    model, vectorizer = None, None

# --- Streamlit Page Config ---
st.set_page_config(
    page_title="AI Spam Detector",
    page_icon="📩",
    layout="wide",
)

# --- Sidebar ---
with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/646/646094.png", width=100)
    st.markdown(
        """
        ## 📬 AI Spam Email Detector  
        Detect spam emails instantly with ML-powered accuracy.
        ---
        **Menu**
        - 🏠 Home
        - 🧠 Predict Email
        - ℹ️ About
        ---
        Made with 💙 by **Yashika Garg**
        """
    )

# --- Styling ---
st.markdown("""
    <style>
        .main {
            background: linear-gradient(to right, #f8fbff, #eef3f9);
            font-family: "Poppins", sans-serif;
        }
        h1, h2, h3, h4 {
            color: #2c3e50;
        }
        .stButton>button {
            background-color: #4A90E2;
            color: white;
            border-radius: 8px;
            padding: 0.6em 1.2em;
            font-weight: 600;
            transition: 0.3s;
        }
        .stButton>button:hover {
            background-color: #357ABD;
        }
        .prediction-card {
            background-color: white;
            border-radius: 15px;
            padding: 25px;
            box-shadow: 0px 4px 20px rgba(0,0,0,0.1);
            margin-top: 20px;
        }
    </style>
""", unsafe_allow_html=True)

# --- Header ---
st.title("📩 Spam Email Detector")
st.subheader("Smart. Fast. Reliable. — Powered by Machine Learning ⚙️")

st.markdown("---")

# --- Email Input Section ---
st.write("### 🧠 Predict a Single Email")

email_input = st.text_area("Paste email content here:", height=200)

if st.button("🚀 Analyze Email"):
    if model is None:
        st.error("Model not found. Please train or load the model first.")
    elif email_input.strip() == "":
        st.warning("Please paste an email to analyze.")
    else:
        # Preprocess input
        cleaned_email = re.sub(r'\W+', ' ', email_input.lower())
        email_vec = vectorizer.transform([cleaned_email])
        prediction = model.predict(email_vec)[0]
        prob = model.predict_proba(email_vec)[0]

        spam_confidence = round(prob[1] * 100, 2)
        ham_confidence = round(prob[0] * 100, 2)

        # --- AI Trust Score USP ---
        ai_trust_score = int(ham_confidence - spam_confidence / 2)
        ai_trust_score = max(0, min(100, ai_trust_score))

        # --- Display Results ---
        st.markdown('<div class="prediction-card">', unsafe_allow_html=True)
        st.subheader("📊 Prediction Results")

        st.write(f"**Prediction:** {'🟥 Spam' if prediction == 1 else '🟩 Ham (Safe)'}")
        st.write(f"**Confidence:** {spam_confidence if prediction == 1 else ham_confidence}%")

        st.progress(ai_trust_score / 100)
        st.write(f"**AI Trust Score:** {ai_trust_score}/100")

        # --- Modern Red-Green Bar Graph ---
        prob_df = pd.DataFrame({
            "Category": ["Ham (Safe)", "Spam (Unsafe)"],
            "Confidence": [ham_confidence, spam_confidence]
        })

        colors = ["#2ecc71", "#e74c3c"]  # Green for Ham, Red for Spam

        fig = px.bar(
            prob_df,
            x="Category",
            y="Confidence",
            text=prob_df["Confidence"].apply(lambda x: f"{x:.1f}%"),
            color="Category",
            color_discrete_sequence=colors,
        )

        fig.update_traces(textposition='outside')
        fig.update_layout(
            title="📊 Confidence Distribution",
            yaxis_title="Confidence (%)",
            xaxis_title=None,
            showlegend=False,
            plot_bgcolor="rgba(0,0,0,0)",
            paper_bgcolor="rgba(0,0,0,0)",
            font=dict(size=14, family="Poppins"),
            yaxis_range=[0, 100],
        )
        st.plotly_chart(fig, use_container_width=True)

        st.markdown('</div>', unsafe_allow_html=True)

# --- About Section ---
st.markdown("---")
st.write("### ℹ️ About")
st.info("""
**AI Spam Detector** uses a Machine Learning model trained on real-world email data.  
It predicts whether an email is *Spam* or *Ham* (safe) with high accuracy.

🧠 **USP: AI Trust Score** — Our unique scoring system that evaluates content safety beyond basic spam detection.

💡 Built using **Python, Streamlit, scikit-learn, and NLP**.
""")
