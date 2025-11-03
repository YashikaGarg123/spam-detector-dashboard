# import os
# import pandas as pd
# import joblib
# from sklearn.model_selection import train_test_split
# from sklearn.feature_extraction.text import TfidfVectorizer
# from sklearn.pipeline import Pipeline
# from sklearn.naive_bayes import MultinomialNB
# from sklearn.metrics import accuracy_score, classification_report
# from nltk.corpus import stopwords
# import nltk

# # Download stopwords (safety check)
# nltk.download('stopwords')

# DATA_PATH = "data/Cleaned_Data.csv"
# MODEL_PATH = "models/spam_model.joblib"

# # ---------------- Helper: Load and prepare data ----------------
# def load_and_prepare(path=DATA_PATH):
#     if not os.path.exists(path):
#         raise FileNotFoundError(f"Dataset not found at {path}")
    
#     df = pd.read_csv(path, encoding='latin-1')
    
#     # Ensure correct columns exist
#     if 'label' not in df.columns or 'text' not in df.columns:
#         raise ValueError("CSV must have columns: 'label' and 'text'")
    
#     df = df[['label', 'text']].dropna()
    
#     # ✅ Normalize label values to 0 (ham) and 1 (spam)
#     df['label'] = df['label'].apply(lambda x: 1 if str(x).lower() in ['spam', '1'] else 0)
    
#     print(f"✅ Loaded dataset with {len(df)} rows after cleaning.")

#     # 💾 NEW: Save cleaned dataset for dashboard
#     os.makedirs("data", exist_ok=True)
#     df.to_csv("data/Cleaned_Data.csv", index=False)
#     print("💾 Cleaned dataset saved to data/Cleaned_Data.csv")

#     return df

# # ---------------- Helper: Train model ----------------
# def train_and_save(df):
#     X = df['text']
#     y = df['label']

#     X_train, X_test, y_train, y_test = train_test_split(
#         X, y, test_size=0.2, random_state=42, stratify=y
#     )

#     pipeline = Pipeline([
#         ('tfidf', TfidfVectorizer(stop_words=stopwords.words('english'))),
#         ('nb', MultinomialNB())
#     ])

#     pipeline.fit(X_train, y_train)
#     preds = pipeline.predict(X_test)
#     acc = accuracy_score(y_test, preds)

#     print("✅ Training complete.")
#     print(f"Accuracy: {acc:.3f}")
#     print("\nClassification Report:\n", classification_report(y_test, preds))

#     # Save model
#     os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
#     joblib.dump(pipeline, MODEL_PATH)
#     print(f"💾 Model saved to {MODEL_PATH}")

#     return pipeline, {"accuracy": acc}

# # ---------------- Run directly ----------------
# if __name__ == "__main__":
#     print("🚀 Training spam detector model...")
#     df = load_and_prepare(DATA_PATH)
#     train_and_save(df)
import pandas as pd
import joblib
import re
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

# ------------------------------
# Load or Create a Small Dataset
# ------------------------------

try:
    df = pd.read_csv("data/Cleaned_Data.csv")
    print("✅ Loaded existing Cleaned_Data.csv")
except FileNotFoundError:
    print("⚠️ No dataset found. Creating a sample one for demo...")
    data = {
        "label": ["ham", "spam", "ham", "spam", "ham"],
        "text": [
            "Hi John, your meeting is scheduled for tomorrow at 10 AM.",
            "Congratulations! You've won a free vacation to Maldives. Click to claim!",
            "Reminder: Your electricity bill is due on 5th March.",
            "You’ve been selected for a $1000 gift card! Claim now!",
            "Your Amazon order has been shipped successfully."
        ]
    }
    df = pd.DataFrame(data)

# ---------------------------------
# Simple text cleaning
# ---------------------------------
def clean_text(text):
    text = re.sub(r'\W+', ' ', str(text).lower())
    return text

df['text'] = df['text'].apply(clean_text)

# ---------------------------------
# Split data
# ---------------------------------
X_train, X_test, y_train, y_test = train_test_split(df['text'], df['label'], test_size=0.2, random_state=42)

# ---------------------------------
# Vectorize and train model
# ---------------------------------
vectorizer = CountVectorizer(stop_words='english')
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

model = MultinomialNB()
model.fit(X_train_vec, y_train)

# ---------------------------------
# Save model and vectorizer
# ---------------------------------
joblib.dump(model, "spam_model.pkl")
joblib.dump(vectorizer, "vectorizer.pkl")

print("✅ Model and Vectorizer saved successfully as spam_model.pkl and vectorizer.pkl!")
