import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import PassiveAggressiveClassifier
from sklearn.metrics import accuracy_score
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
    tfidf_vectorizer = TfidfVectorizer(stop_words='english', max_df=0.7)
    tfidf_train = tfidf_vectorizer.fit_transform(x_train)
    tfidf_test = tfidf_vectorizer.transform(x_test)
    
    print("Training model (PassiveAggressiveClassifier)...")
    pac = PassiveAggressiveClassifier(max_iter=50)
    pac.fit(tfidf_train, y_train)
    
    print("Evaluating...")
    y_pred = pac.predict(tfidf_test)
    score = accuracy_score(y_test, y_pred)
    print(f'Final Accuracy: {round(score*100, 2)}%')
    
    print("Saving model and vectorizer...")
    joblib.dump(pac, 'fake_news_model.pkl')
    joblib.dump(tfidf_vectorizer, 'tfidf_vectorizer.pkl')
    print("Success! Saved as fake_news_model.pkl and tfidf_vectorizer.pkl")

if __name__ == "__main__":
    train_model()
