import joblib
from newspaper import Article
import os

def predict_from_url(url):
    # Load model and vectorizer
    if not os.path.exists('fake_news_model.pkl') or not os.path.exists('tfidf_vectorizer.pkl'):
        print("Error: Trained model not found. Please run train_model.py first.")
        return

    model = joblib.load('fake_news_model.pkl')
    tfidf_vectorizer = joblib.load('tfidf_vectorizer.pkl')

    print(f"Scraping article from: {url}...")
    try:
        article = Article(url)
        article.download()
        article.parse()
        
        content = article.title + " " + article.text
        
        if not article.text.strip():
            print("Error: Could not extract text from the URL. (May be behind a paywall or JS-heavy)")
            return

        # Vectorize
        vectorized_text = tfidf_vectorizer.transform([content])
        
        # Predict
        prediction = model.predict(vectorized_text)[0]
        
        # Result mapping (0: Fake, 1: Real - assuming WELFake labels)
        result = "REAL" if prediction == 1 else "FAKE"
        print(f"\n--- Prediction Results ---")
        print(f"Title: {article.title}")
        print(f"Classification: {result}")
        print(f"--------------------------")

    except Exception as e:
        print(f"Error during scraping or prediction: {e}")

if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        predict_from_url(sys.argv[1])
    else:
        test_url = input("Enter a news URL to classify: ")
        predict_from_url(test_url)
