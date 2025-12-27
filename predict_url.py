import joblib
from newspaper import Article
import os

def predict_from_url(url, confidence_threshold=0.7):
    """
    Predict whether a news article from a given URL is Real or Fake with confidence scoring.
    
    Args:
        url (str): URL of the news article to classify
        confidence_threshold (float): Minimum confidence threshold for certain predictions
        
    Returns:
        dict: Prediction results with confidence and uncertainty handling
    """
    # Load model and vectorizer
    if not os.path.exists('fake_news_model.pkl') or not os.path.exists('tfidf_vectorizer.pkl'):
        print("Error: Trained model not found. Please run train_model.py first.")
        return {"error": "Model not found"}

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
            return {"error": "Could not extract text"}

        # Vectorize
        vectorized_text = tfidf_vectorizer.transform([content])
        
        # Get prediction and probabilities
        prediction = model.predict(vectorized_text)[0]
        probabilities = model.predict_proba(vectorized_text)[0]
        confidence = max(probabilities)
        
        # Result mapping (0: Fake, 1: Real - assuming WELFake labels)
        result = "REAL" if prediction == 1 else "FAKE"
        
        # Determine uncertainty
        if confidence < confidence_threshold:
            uncertainty_level = "HIGH"
            classification = f"UNCERTAIN (likely {result})"
        elif confidence < 0.85:
            uncertainty_level = "MEDIUM"
            classification = result
        else:
            uncertainty_level = "LOW"
            classification = result
        
        print(f"\n--- Prediction Results ---")
        print(f"Title: {article.title}")
        print(f"Classification: {classification}")
        print(f"Confidence: {confidence:.1%}")
        print(f"Uncertainty Level: {uncertainty_level}")
        print(f"Probabilities - FAKE: {probabilities[0]:.1%}, REAL: {probabilities[1]:.1%}")
        print(f"--------------------------")
        
        return {
            "title": article.title,
            "prediction": result,
            "confidence": confidence,
            "uncertainty_level": uncertainty_level,
            "probabilities": {
                "fake": probabilities[0],
                "real": probabilities[1]
            },
            "classification": classification
        }

    except Exception as e:
        error_msg = f"Error during scraping or prediction: {e}"
        print(error_msg)
        return {"error": error_msg}

if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1:
        url = sys.argv[1]
        # Optional confidence threshold as second argument
        threshold = float(sys.argv[2]) if len(sys.argv) > 2 else 0.7
        predict_from_url(url, threshold)
    else:
        test_url = input("Enter a news URL to classify: ")
        predict_from_url(test_url)
