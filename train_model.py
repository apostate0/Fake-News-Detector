import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib
import os

def train_model():
    print("Loading dataset...")
    if not os.path.exists('WELFake_Dataset.csv'):
        print("Error: WELFake_Dataset.csv not found!")
        return

    df = pd.read_csv('WELFake_Dataset.csv')
    
    print("Preprocessing...")
    df.dropna(subset=['text', 'label'], inplace=True)
    df['content'] = df['title'].fillna('') + " " + df['text']
    
    print("Splitting data...")
    x_train, x_test, y_train, y_test = train_test_split(df['content'], df['label'], test_size=0.2, random_state=42)
    
    print("Vectorizing...")
    # Limit features to prevent memory issues
    tfidf_vectorizer = TfidfVectorizer(stop_words='english', max_df=0.7, max_features=10000)
    tfidf_train = tfidf_vectorizer.fit_transform(x_train)
    tfidf_test = tfidf_vectorizer.transform(x_test)
    
    print("Training model (LogisticRegression)...")
    model = LogisticRegression(max_iter=1000, random_state=42)
    model.fit(tfidf_train, y_train)
    
    print("Evaluating...")
    y_pred = model.predict(tfidf_test)
    y_proba = model.predict_proba(tfidf_test)
    
    score = accuracy_score(y_test, y_pred)
    print(f'Final Accuracy: {round(score*100, 2)}%')
    
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=['FAKE', 'REAL']))
    
    # Calculate confidence statistics
    confidence_scores = y_proba.max(axis=1)
    low_confidence = (confidence_scores < 0.7).sum()
    print(f"\nConfidence Analysis:")
    print(f"Average confidence: {confidence_scores.mean():.3f}")
    print(f"Low confidence predictions (<70%): {low_confidence}/{len(confidence_scores)} ({low_confidence/len(confidence_scores)*100:.1f}%)")
    
    print("Saving model and vectorizer...")
    joblib.dump(model, 'fake_news_model.pkl')
    joblib.dump(tfidf_vectorizer, 'tfidf_vectorizer.pkl')
    print("Success! Saved as fake_news_model.pkl and tfidf_vectorizer.pkl")

if __name__ == "__main__":
    train_model()
