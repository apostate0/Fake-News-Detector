import joblib
import os

def demo_prediction():
    """Demo with confidence scoring and uncertainty handling"""
    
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
        },
        {
            "title": "Blackouts disrupt Ukraine's feed production",
            "text": "Energy shortages and power outages are significantly impacting Ukraine's agricultural sector, particularly animal feed production facilities across the country."
        }
    ]

    print("--- Fake News Detector Demo with Confidence Scoring ---\n")
    
    for i, sample in enumerate(samples, 1):
        content = sample['title'] + " " + sample['text']
        vectorized = tfidf_vectorizer.transform([content])
        
        # Get prediction and probabilities
        prediction = model.predict(vectorized)[0]
        probabilities = model.predict_proba(vectorized)[0]
        confidence = max(probabilities)
        
        result = "REAL" if prediction == 1 else "FAKE"
        
        # Determine uncertainty
        if confidence < 0.7:
            uncertainty_level = "HIGH"
            classification = f"UNCERTAIN (likely {result})"
        elif confidence < 0.85:
            uncertainty_level = "MEDIUM"
            classification = result
        else:
            uncertainty_level = "LOW"
            classification = result
        
        print(f"Sample {i}:")
        print(f"Title: {sample['title']}")
        print(f"Classification: {classification}")
        print(f"Confidence: {confidence:.1%}")
        print(f"Uncertainty Level: {uncertainty_level}")
        print(f"Probabilities - FAKE: {probabilities[0]:.1%}, REAL: {probabilities[1]:.1%}")
        print("-" * 50)

if __name__ == "__main__":
    demo_prediction()
