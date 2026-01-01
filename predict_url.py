import joblib
from newspaper import Article
import os
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# Try to import wordcloud, install if not available
try:
    from wordcloud import WordCloud
    WORDCLOUD_AVAILABLE = True
except ImportError:
    print("Installing wordcloud library...")
    import subprocess
    import sys
    subprocess.check_call([sys.executable, "-m", "pip", "install", "wordcloud"])
    from wordcloud import WordCloud
    WORDCLOUD_AVAILABLE = True

# Set style for better visualizations
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

def predict_from_url(url, confidence_threshold=0.7, show_visualizations=False):
    """
    Predict whether a news article from a given URL is Real or Fake with confidence scoring.
    
    Args:
        url (str): URL of the news article to classify
        confidence_threshold (float): Minimum confidence threshold for certain predictions
        show_visualizations (bool): Whether to show detailed visualizations
        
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
        
        # Show visualizations if requested
        if show_visualizations:
            # Ask user for visualization preference
            viz_type = input("Choose visualization type (1: All at once, 2: Sequential): ").strip()
            sequential = viz_type == '2'
            show_comprehensive_visualizations(article, prediction, probabilities, confidence, 
                                            uncertainty_level, vectorized_text, tfidf_vectorizer, sequential)
        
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

def show_comprehensive_visualizations(article, prediction, probabilities, confidence, 
                                   uncertainty_level, vectorized_text, tfidf_vectorizer, sequential=False):
    """Display comprehensive visualizations for the prediction analysis"""
    
    result = "REAL" if prediction == 1 else "FAKE"
    feature_names = tfidf_vectorizer.get_feature_names_out()
    tfidf_scores = vectorized_text.toarray()[0]
    
    # Get top features
    top_indices = tfidf_scores.argsort()[-10:][::-1]
    top_words = [feature_names[i] for i in top_indices if tfidf_scores[i] > 0]
    top_scores = [tfidf_scores[i] for i in top_indices if tfidf_scores[i] > 0]
    
    text_length = len(article.text)
    word_count = len(article.text.split())
    title_length = len(article.title)
    
    if sequential:
        show_sequential_visualizations(article, prediction, probabilities, confidence, 
                                       uncertainty_level, top_words, top_scores, 
                                       text_length, word_count, title_length, result)
    else:
        show_all_at_once_visualizations(article, prediction, probabilities, confidence, 
                                      uncertainty_level, vectorized_text, tfidf_vectorizer, 
                                      result, top_words, top_scores, text_length, word_count, title_length)

def show_sequential_visualizations(article, prediction, probabilities, confidence, 
                                 uncertainty_level, top_words, top_scores, 
                                 text_length, word_count, title_length, result):
    """Display visualizations one at a time"""
    
    print("Showing visualizations sequentially. Close each plot to continue.")
    
    visualizations = [
        ("Confidence Gauge", lambda: show_confidence_gauge(confidence, result)),
        ("Probability Distribution", lambda: show_probability_distribution(probabilities)),
        ("Influential Words", lambda: show_influential_words(top_words, top_scores)),
        ("Article Metrics", lambda: show_article_metrics(text_length, word_count, title_length)),
        ("Uncertainty Level", lambda: show_uncertainty_level(uncertainty_level, confidence)),
        ("Word Cloud", lambda: show_word_cloud(article)),
        ("Text Summary", lambda: show_text_summary(article, result, confidence, uncertainty_level, 
                                                  probabilities, top_words, top_scores, 
                                                  text_length, word_count, title_length))
    ]
    
    for i, (name, func) in enumerate(visualizations, 1):
        print(f"[{i}/{len(visualizations)}] Showing {name}...")
        func()

def show_all_at_once_visualizations(article, prediction, probabilities, confidence, 
                                  uncertainty_level, vectorized_text, tfidf_vectorizer, 
                                  result, top_words, top_scores, text_length, word_count, title_length):
    """Display all visualizations at once"""
    
    # Create comprehensive visualization
    fig = plt.figure(figsize=(16, 12))
    
    # 1. Prediction Confidence Gauge
    ax1 = plt.subplot(2, 3, 1)
    colors = ['#ff4444' if result == 'FAKE' else '#44ff44']
    ax1.barh(['Prediction'], [confidence], color=colors, alpha=0.7)
    ax1.set_xlim(0, 1)
    ax1.set_title(f'Prediction Confidence: {confidence:.1%}', fontsize=14, fontweight='bold')
    ax1.axvline(x=0.7, color='orange', linestyle='--', alpha=0.7, label='Confidence Threshold')
    ax1.axvline(x=0.85, color='green', linestyle='--', alpha=0.7, label='High Confidence')
    ax1.legend()
    
    # 2. Probability Distribution
    ax2 = plt.subplot(2, 3, 2)
    labels = ['FAKE', 'REAL']
    colors_pie = ['#ff6666', '#66ff66']
    ax2.pie(probabilities, labels=labels, colors=colors_pie, autopct='%1.1f%%', startangle=90)
    ax2.set_title('Probability Distribution', fontsize=14, fontweight='bold')
    
    # 3. Top Influential Words (TF-IDF)
    ax3 = plt.subplot(2, 3, 3)
    if top_words:
        bars = ax3.barh(range(len(top_words)), top_scores, color='skyblue', alpha=0.7)
        ax3.set_yticks(range(len(top_words)))
        ax3.set_yticklabels(top_words)
        ax3.set_xlabel('TF-IDF Score')
        ax3.set_title('Top Influential Words', fontsize=14, fontweight='bold')
        ax3.grid(axis='x', alpha=0.3)
    else:
        ax3.text(0.5, 0.5, 'No significant words found', ha='center', va='center', transform=ax3.transAxes)
        ax3.set_title('Top Influential Words', fontsize=14, fontweight='bold')
    
    # 4. Text Analysis Metrics
    ax4 = plt.subplot(2, 3, 4)
    metrics = ['Text Length', 'Word Count', 'Title Length']
    values = [text_length, word_count, title_length]
    bars = ax4.bar(metrics, values, color=['#ff9999', '#99ff99', '#9999ff'], alpha=0.7)
    ax4.set_ylabel('Count')
    ax4.set_title('Article Metrics', fontsize=14, fontweight='bold')
    ax4.grid(axis='y', alpha=0.3)
    
    # Add value labels on bars
    for bar, value in zip(bars, values):
        ax4.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(values)*0.01,
                f'{value:,}', ha='center', va='bottom')
    
    # 5. Confidence Level Indicator
    ax5 = plt.subplot(2, 3, 5)
    confidence_levels = ['LOW', 'MEDIUM', 'HIGH']
    confidence_colors = ['#44ff44', '#ffff44', '#ff4444']
    current_level_idx = confidence_levels.index(uncertainty_level)
    
    bars = ax5.bar(confidence_levels, [1, 1, 1], color=confidence_colors, alpha=0.3)
    bars[current_level_idx].set_alpha(1.0)
    ax5.set_ylim(0, 1.2)
    ax5.set_title(f'Uncertainty Level: {uncertainty_level}', fontsize=14, fontweight='bold')
    ax5.set_ylabel('Level')
    ax5.grid(axis='y', alpha=0.3)
    
    # Remove y-axis labels for clarity
    ax5.set_yticks([])
    
    # 6. Word Cloud
    ax6 = plt.subplot(2, 3, 6)
    try:
        content = article.title + " " + article.text
        wordcloud = WordCloud(width=400, height=200, background_color='white',
                             colormap='viridis', max_words=50).generate(content)
        ax6.imshow(wordcloud, interpolation='bilinear')
        ax6.axis('off')
        ax6.set_title('Word Cloud', fontsize=14, fontweight='bold')
    except:
        ax6.text(0.5, 0.5, 'Word Cloud unavailable', ha='center', va='center', transform=ax6.transAxes)
        ax6.set_title('Word Cloud', fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    plt.show()
    
    # Print detailed results
    show_text_summary(article, result, confidence, uncertainty_level, 
                     probabilities, top_words, top_scores, 
                     text_length, word_count, title_length)

def show_confidence_gauge(confidence, result):
    """Show confidence gauge visualization"""
    plt.figure(figsize=(10, 3))
    colors = ['#ff4444' if result == 'FAKE' else '#44ff44']
    plt.barh(['Prediction'], [confidence], color=colors, alpha=0.7, height=0.3)
    plt.xlim(0, 1)
    plt.title(f'Prediction Confidence: {confidence:.1%}', fontsize=16, fontweight='bold')
    plt.axvline(x=0.7, color='orange', linestyle='--', alpha=0.7, label='Confidence Threshold (70%)')
    plt.axvline(x=0.85, color='green', linestyle='--', alpha=0.7, label='High Confidence (85%)')
    plt.legend()
    plt.xlabel('Confidence Level')
    plt.tight_layout()
    plt.show()

def show_probability_distribution(probabilities):
    """Show probability distribution pie chart"""
    plt.figure(figsize=(8, 6))
    labels = ['FAKE', 'REAL']
    colors_pie = ['#ff6666', '#66ff66']
    plt.pie(probabilities, labels=labels, colors=colors_pie, 
            autopct='%1.1f%%', startangle=90, textprops={'fontsize': 14})
    plt.title('Probability Distribution', fontsize=16, fontweight='bold')
    plt.axis('equal')
    plt.tight_layout()
    plt.show()

def show_influential_words(top_words, top_scores):
    """Show influential words visualization"""
    plt.figure(figsize=(12, 8))
    if top_words:
        bars = plt.barh(range(len(top_words)), top_scores, color='skyblue', alpha=0.7)
        plt.yticks(range(len(top_words)), top_words)
        plt.xlabel('TF-IDF Score', fontsize=12)
        plt.title(f'Top {len(top_words)} Influential Words', fontsize=16, fontweight='bold')
        plt.grid(axis='x', alpha=0.3)
        
        # Add value labels on bars
        for i, (bar, score) in enumerate(zip(bars, top_scores)):
            plt.text(bar.get_width() + max(top_scores)*0.01, bar.get_y() + bar.get_height()/2,
                    f'{score:.4f}', ha='left', va='center', fontsize=10)
        
        plt.tight_layout()
        plt.show()
    else:
        plt.text(0.5, 0.5, 'No significant words found', ha='center', va='center', 
                transform=plt.gca().transAxes, fontsize=14)
        plt.title('Top Influential Words', fontsize=16, fontweight='bold')
        plt.show()

def show_article_metrics(text_length, word_count, title_length):
    """Show article metrics visualization"""
    plt.figure(figsize=(10, 6))
    metrics = ['Text Length\n(characters)', 'Word Count\n(words)', 'Title Length\n(characters)']
    values = [text_length, word_count, title_length]
    colors = ['#ff9999', '#99ff99', '#9999ff']
    
    bars = plt.bar(metrics, values, color=colors, alpha=0.7)
    plt.ylabel('Count', fontsize=12)
    plt.title('Article Metrics', fontsize=16, fontweight='bold')
    plt.grid(axis='y', alpha=0.3)
    
    # Add value labels on bars
    for bar, value in zip(bars, values):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + max(values)*0.01,
                f'{value:,}', ha='center', va='bottom', fontsize=12, fontweight='bold')
    
    plt.tight_layout()
    plt.show()

def show_uncertainty_level(uncertainty_level, confidence):
    """Show uncertainty level visualization"""
    plt.figure(figsize=(8, 5))
    confidence_levels = ['LOW\nConfidence', 'MEDIUM\nConfidence', 'HIGH\nUncertainty']
    confidence_colors = ['#44ff44', '#ffff44', '#ff4444']
    current_level_idx = confidence_levels.index(uncertainty_level + '\nUncertainty') if uncertainty_level == 'HIGH' else confidence_levels.index(uncertainty_level + '\nConfidence')
    
    bars = plt.bar(confidence_levels, [1, 1, 1], color=confidence_colors, alpha=0.3)
    bars[current_level_idx].set_alpha(1.0)
    plt.ylim(0, 1.2)
    plt.title(f'Uncertainty Level: {uncertainty_level}', fontsize=16, fontweight='bold')
    plt.ylabel('Level')
    plt.grid(axis='y', alpha=0.3)
    
    # Remove y-axis labels for clarity
    plt.yticks([])
    
    # Add percentage text
    plt.text(current_level_idx, 0.5, f'{confidence:.1%}', 
            ha='center', va='center', fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    plt.show()

def show_word_cloud(article):
    """Show word cloud visualization"""
    if not WORDCLOUD_AVAILABLE:
        print("WordCloud library not available")
        return
        
    plt.figure(figsize=(12, 8))
    try:
        content = article.title + " " + article.text
        wordcloud = WordCloud(width=800, height=400, background_color='white',
                             colormap='viridis', max_words=100).generate(content)
        plt.imshow(wordcloud, interpolation='bilinear')
        plt.axis('off')
        plt.title('Word Cloud', fontsize=16, fontweight='bold')
        plt.tight_layout()
        plt.show()
    except Exception as e:
        plt.text(0.5, 0.5, f'Word Cloud unavailable: {e}', ha='center', va='center', 
                transform=plt.gca().transAxes, fontsize=14)
        plt.title('Word Cloud', fontsize=16, fontweight='bold')
        plt.show()

def show_text_summary(article, result, confidence, uncertainty_level, probabilities, 
                     top_words, top_scores, text_length, word_count, title_length):
    """Show detailed text summary"""
    print(f"\n{'='*60}")
    print(f"ARTICLE TITLE: {article.title}")
    print(f"{'='*60}")
    print(f"CLASSIFICATION: {result}")
    print(f"CONFIDENCE: {confidence:.1%}")
    print(f"UNCERTAINTY LEVEL: {uncertainty_level}")
    print(f"PROBABILITIES - FAKE: {probabilities[0]:.1%}, REAL: {probabilities[1]:.1%}")
    print(f"{'='*60}")
    
    if top_words:
        print(f"\nTOP INFLUENTIAL WORDS:")
        for i, (word, score) in enumerate(zip(top_words, top_scores)):
            print(f"  {i+1}. {word}: {score:.4f}")
    
    print(f"\nARTICLE METRICS:")
    print(f"  Text Length: {text_length:,} characters")
    print(f"  Word Count: {word_count:,} words")
    print(f"  Title Length: {title_length:,} characters")

if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1:
        url = sys.argv[1]
        # Optional confidence threshold as second argument
        threshold = float(sys.argv[2]) if len(sys.argv) > 2 else 0.7
        # Optional visualization flag as third argument
        show_viz = len(sys.argv) > 3 and sys.argv[3].lower() in ['true', '1', 'yes', 'viz']
        predict_from_url(url, threshold, show_viz)
    else:
        test_url = input("Enter a news URL to classify: ")
        viz_choice = input("Show visualizations? (y/n): ").strip().lower()
        show_viz = viz_choice in ['y', 'yes', '1', 'true']
        predict_from_url(test_url, show_visualizations=show_viz)
