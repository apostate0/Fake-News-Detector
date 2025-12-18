import joblib
import os

def demo_prediction():
    if not os.path.exists('fake_news_model.pkl'):
        print("Error: Model not found. Run train_model.py first.")
        return

    model = joblib.load('fake_news_model.pkl')
    tfidf_vectorizer = joblib.load('tfidf_vectorizer.pkl')

    samples = [
        {
            "title": "NASA Finds Life on Mars",
            "text": "In a shocking discovery, NASA scientists have confirmed that a secret colony of humans has been living on Mars for decades, hidden from the public eye."
        },
        {
            "title": "Federal Reserve Holds Interest Rates Steady",
            "text": "The Federal Reserve announced today that it will maintain current interest rates, citing a stable inflation outlook and robust labor market data."
        }
    ]

    print("--- Fake News Detector Demo ---\n")
    for s in samples:
        content = s['title'] + " " + s['text']
        vectorized = tfidf_vectorizer.transform([content])
        prediction = model.predict(vectorized)[0]
        result = "REAL" if prediction == 1 else "FAKE"
        
        print(f"Title: {s['title']}")
        print(f"Prediction: {result}")
        print("-" * 30)

if __name__ == "__main__":
    demo_prediction()
