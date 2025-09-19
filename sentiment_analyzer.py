#Project: Sentiment Analysis AI Tool
#Student Names: Daniel Aparicio, Rachel Simkho.

import streamlit as st
import pandas as pd
import numpy as np
import io
import re
import string
from textblob import TextBlob
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.preprocessing import LabelEncoder
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
import seaborn as sns
import matplotlib.pyplot as plt
import pickle
import warnings
warnings.filterwarnings('ignore')

try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords')

class SentimentAnalyzer:
    def __init__(self):
        self.vectorizer = TfidfVectorizer(max_features=5000, stop_words='english')
        self.model = None
        self.label_encoder = LabelEncoder()
        self.stemmer = PorterStemmer()
        self.stop_words = set(stopwords.words('english'))
        
    def preprocess_text(self, text):
        """Clean and preprocess text data"""
        if pd.isna(text):
            return ""
        
        text = text.lower()
        
        text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
        
        text = re.sub(r'@\w+|#\w+', '', text)
        
        text = ' '.join(text.split())
        
        text = re.sub(r'[^\w\s!?.]', ' ', text)
        
        text = re.sub(r'\b\d+\b', '', text)
        
        words = text.split()
        
        important_sentiment_words = {'not', 'no', 'never', 'nothing', 'none', 'nobody', 
                                   'nowhere', 'neither', 'nor', 'barely', 'hardly', 
                                   'scarcely', 'seldom', 'rarely'}
        
        filtered_words = []
        for word in words:
           
            clean_word = re.sub(r'[^\w]', '', word)
            if clean_word and (len(clean_word) > 2 or clean_word in important_sentiment_words):
                if clean_word not in self.stop_words or clean_word in important_sentiment_words:
                    
                    if len(clean_word) > 3:
                        filtered_words.append(self.stemmer.stem(clean_word))
                    else:
                        filtered_words.append(clean_word)
        
        return ' '.join(filtered_words)
    
    def create_sample_dataset(self):
        """Create a sample dataset for demonstration"""
        sample_data = [
            ("I love this product! It's amazing and works perfectly. It could not be better.", "positive"),
            ("This is the worst experience ever. Completely disappointed.", "negative"),
            ("The product is okay, nothing special but not bad either.", "neutral"),
            ("Excellent quality and fast delivery. Highly recommended!", "positive"),
            ("Poor customer service and defective product.", "negative"),
            ("Average product with decent features.", "neutral"),
            ("Outstanding! Best purchase I've made this year.", "positive"),
            ("Terrible quality, waste of money.", "negative"),
            ("It's fine, meets basic requirements.", "neutral"),
            ("Fantastic results! Exceeded my expectations.", "positive"),
            ("Horrible experience, will never buy again.", "negative"),
            ("Acceptable quality for the price point.", "neutral"),
            ("Incredible value and amazing features!", "positive"),
            ("Disappointing performance and poor build quality.", "negative"),
            ("Standard product, nothing remarkable.", "neutral"),
            ("Perfect! Exactly what I was looking for.", "positive"),
            ("Awful customer support and delayed shipping.", "negative"),
            ("Decent product with room for improvement.", "neutral"),
            ("Superb quality and excellent design!", "positive"),
            ("Unsatisfactory results and overpriced.", "negative"),
            ("Absolutely wonderful experience!", "positive"),
            ("Great job, keep it up!", "positive"),
            ("Beautiful design and user friendly", "positive"),
            ("Happy with my purchase", "positive"),
            ("Impressed by the quality", "positive"),
            ("Hate this product completely", "negative"),
            ("Worst decision ever made", "negative"),
            ("Broken and useless", "negative"),
            ("Very disappointed with service", "negative"),
            ("Regret buying this", "negative"),
            ("It works as expected", "neutral"),
            ("Regular product nothing more", "neutral"),
            ("Standard quality item", "neutral"),
            ("Does what it says", "neutral"),
            ("Basic functionality provided", "neutral"),
            ("Cool!", "positive"),
            ("Very good idea!", "positive"),
            ("Great product, I love how its made.", "positive"),
            ("Sad that human creativity is outsourced. A disturbing practice. Watching it is bugging me out.", "negative"),
            ("A gorgeous video. perfect work.", "positive"),
            ("Cruel", "negative")
        ]
        
        df = pd.DataFrame(sample_data, columns=['text', 'sentiment'])
        return df
    
    def train_model(self, df, algorithm='naive_bayes'):
        """Train the sentiment analysis model"""
        
        df['cleaned_text'] = df['text'].apply(self.preprocess_text)
        
        print("Sample preprocessing results:")
        for i in range(min(3, len(df))):
            print(f"Original: {df['text'].iloc[i]}")
            print(f"Cleaned: {df['cleaned_text'].iloc[i]}")
            print(f"Sentiment: {df['sentiment'].iloc[i]}")
            print("---")
        
        X = self.vectorizer.fit_transform(df['cleaned_text'])
        y = self.label_encoder.fit_transform(df['sentiment'])
        
        unique, counts = np.unique(y, return_counts=True)
        print(f"Class distribution: {dict(zip(self.label_encoder.classes_, counts))}")
        
        if len(df) < 10:
            
            X_train, X_test, y_train, y_test = X, X, y, y
            print("Dataset too small - using full dataset for both training and testing")
        else:
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.3, random_state=42, stratify=y
            )
        
        if algorithm == 'naive_bayes':
            self.model = MultinomialNB(alpha=0.1)
        elif algorithm == 'logistic_regression':
            self.model = LogisticRegression(random_state=42, max_iter=1000, C=0.1)
        elif algorithm == 'svm':
            self.model = SVC(random_state=42, probability=True, C=0.1)
        
        self.model.fit(X_train, y_train)
        
        y_pred = self.model.predict(X_test)
        accuracy = accuracy_score(y_test, y_pred)
        
        return accuracy, X_test, y_test, y_pred
    
    def predict_sentiment(self, text):
        """Predict sentiment for a single text"""
        if self.model is None:
            return "Model not trained yet!"
        
        cleaned_text = self.preprocess_text(text)
        text_vectorized = self.vectorizer.transform([cleaned_text])
        prediction = self.model.predict(text_vectorized)[0]
        probability = self.model.predict_proba(text_vectorized)[0]
        
        sentiment = self.label_encoder.inverse_transform([prediction])[0]
        confidence = max(probability) * 100
        
        return sentiment, confidence
    
    def predict_batch(self, texts):
        """Predict sentiment for multiple texts"""
        results = []
        for text in texts:
            sentiment, confidence = self.predict_sentiment(text)
            results.append({
                'text': text,
                'sentiment': sentiment,
                'confidence': confidence
            })
        return pd.DataFrame(results)

def main():
    st.set_page_config(page_title="Sentiment Analysis AI Tool", page_icon="🤔", layout="wide")
    
    st.title("🤔 Custom Sentiment Analysis AI Tool")
    st.markdown("---")
    
    if 'analyzer' not in st.session_state:
        st.session_state.analyzer = SentimentAnalyzer()
        st.session_state.model_trained = False
    
    with st.sidebar:
        st.header("Model Configuration")
        
        algorithm = st.selectbox(
            "Choose Algorithm:",
            ["naive_bayes", "logistic_regression", "svm"],
            help="Select the machine learning algorithm for sentiment classification"
        )
        
        st.subheader("Data Source")
        data_option = st.radio(
            "Choose data source:",
            ["Use Sample Dataset", "Upload Custom Dataset"]
        )
        
        if st.button("Train Model", type="primary"):
            with st.spinner("Training model..."):
                if data_option == "Use Sample Dataset":
                    df = st.session_state.analyzer.create_sample_dataset()
                else:
                    st.error("Custom dataset upload not implemented in this demo. Using sample dataset.")
                    df = st.session_state.analyzer.create_sample_dataset()
                
                accuracy, X_test, y_test, y_pred = st.session_state.analyzer.train_model(df, algorithm)
                st.session_state.model_trained = True
                st.session_state.accuracy = accuracy
                
                st.success(f"Model trained successfully!")
                st.metric("Accuracy", f"{accuracy:.2%}")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.header("Sentiment Analysis")
        
        if not st.session_state.model_trained:
            st.warning("Please train the model first using the sidebar controls.")
        else:
            st.subheader("Analyze Single Text")
            user_input = st.text_area(
                "Enter text to analyze:",
                placeholder="Type your text here...",
                height=100
            )
            
            if st.button("Analyze Sentiment") and user_input:
                sentiment, confidence = st.session_state.analyzer.predict_sentiment(user_input)
                
                if sentiment == "positive":
                    st.success(f"**Sentiment:** {sentiment.title()} 😊")
                elif sentiment == "negative":
                    st.error(f"**Sentiment:** {sentiment.title()} 😞")
                else:
                    st.info(f"**Sentiment:** {sentiment.title()} 😐")
                
                st.metric("Confidence", f"{confidence:.1f}%")
            
            st.subheader("Batch Analysis")
            batch_texts = st.text_area(
                "Enter multiple texts (one per line):",
                placeholder="Enter each text on a new line...",
                height=150
            )
            
            if st.button("Analyze Batch") and batch_texts:
                texts = [text.strip() for text in batch_texts.split('\n') if text.strip()]
                results_df = st.session_state.analyzer.predict_batch(texts)
                
                st.dataframe(
                    results_df,
                    use_container_width=True,
                    column_config={
                        "sentiment": st.column_config.TextColumn(
                            "Sentiment",
                            help="Predicted sentiment"
                        ),
                        "confidence": st.column_config.NumberColumn(
                            "Confidence %",
                            help="Model confidence",
                            format="%.1f%%"
                        )
                    }
                )
                
                csv = results_df.to_csv(index=False)
                st.download_button(
                    "Download Results as CSV",
                    csv,
                    "sentiment_analysis_results.csv",
                    "text/csv"
                )
    
    with col2:
        st.header("Model Information")
        
        if st.session_state.model_trained:
            st.subheader("Performance Metrics")
            st.metric("Model Accuracy", f"{st.session_state.accuracy:.2%}")
            
            st.subheader("Quick Test Examples")
            test_examples = [
                "I love this amazing product!",
                "This is terrible and disappointing.",
                "It's okay, nothing special."
            ]
            
            for example in test_examples:
                with st.expander(f"Test: '{example[:30]}...'"):
                    sentiment, confidence = st.session_state.analyzer.predict_sentiment(example)
                    st.write(f"**Sentiment:** {sentiment}")
                    st.write(f"**Confidence:** {confidence:.1f}%")
        else:
            st.info("Train a model to see performance metrics and examples.")
        
        st.subheader("About This Tool")
        st.write("""
        This sentiment analysis tool uses machine learning to classify text as:
        - **Positive** 😊
        - **Negative** 😞  
        - **Neutral** 😐
        
        **Features:**
        - Multiple ML algorithms
        - Text preprocessing
        - Batch analysis
        - Confidence scores
        - CSV export
        """)

if __name__ == "__main__":
    main()