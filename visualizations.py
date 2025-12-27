import joblib
from newspaper import Article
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

class NewsAnalyzer:
    def __init__(self):
        """Initialize the analyzer by loading model and vectorizer"""
        self.model = joblib.load('fake_news_model.pkl')
        self.tfidf_vectorizer = joblib.load('tfidf_vectorizer.pkl')
        self.current_article = None
        self.current_prediction = None
        self.current_probabilities = None
        self.current_confidence = None
        
    def analyze_article(self, url):
        """Analyze a news article and store results for visualization"""
        try:
            print(f"Analyzing article from: {url}")
            print("=" * 60)
            
            # Download and parse the article
            article = Article(url)
            article.download()
            article.parse()
            
            # Combine title and text for prediction
            content = article.title + " " + article.text
            
            if not article.text.strip():
                print("Error: Could not extract text from the URL.")
                return False
            
            # Vectorize the content
            vectorized_text = self.tfidf_vectorizer.transform([content])
            
            # Get prediction and probabilities
            prediction = self.model.predict(vectorized_text)[0]
            probabilities = self.model.predict_proba(vectorized_text)[0]
            confidence = max(probabilities)
            
            # Store results
            self.current_article = article
            self.current_prediction = prediction
            self.current_probabilities = probabilities
            self.current_confidence = confidence
            self.vectorized_text = vectorized_text
            
            # Map prediction to label (0: Fake, 1: Real)
            result = "REAL" if prediction == 1 else "FAKE"
            
            print(f"Analysis complete!")
            print(f"Title: {article.title}")
            print(f"Prediction: {result}")
            print(f"Confidence: {confidence:.1%}")
            
            return True
            
        except Exception as e:
            error_msg = f"Error during analysis: {e}"
            print(error_msg)
            return False
    
    def show_confidence_gauge(self):
        """Display prediction confidence gauge"""
        if self.current_article is None:
            print("Please analyze an article first using analyze_article(url)")
            return
            
        result = "REAL" if self.current_prediction == 1 else "FAKE"
        
        plt.figure(figsize=(10, 3))
        colors = ['#ff4444' if result == 'FAKE' else '#44ff44']
        plt.barh(['Prediction'], [self.current_confidence], color=colors, alpha=0.7, height=0.3)
        plt.xlim(0, 1)
        plt.title(f'Prediction Confidence: {self.current_confidence:.1%}', fontsize=16, fontweight='bold')
        plt.axvline(x=0.7, color='orange', linestyle='--', alpha=0.7, label='Confidence Threshold (70%)')
        plt.axvline(x=0.85, color='green', linestyle='--', alpha=0.7, label='High Confidence (85%)')
        plt.legend()
        plt.xlabel('Confidence Level')
        plt.tight_layout()
        plt.show()
    
    def show_probability_distribution(self):
        """Display probability distribution pie chart"""
        if self.current_article is None:
            print("Please analyze an article first using analyze_article(url)")
            return
            
        plt.figure(figsize=(8, 6))
        labels = ['FAKE', 'REAL']
        colors_pie = ['#ff6666', '#66ff66']
        plt.pie(self.current_probabilities, labels=labels, colors=colors_pie, 
                autopct='%1.1f%%', startangle=90, textprops={'fontsize': 14})
        plt.title('Probability Distribution', fontsize=16, fontweight='bold')
        plt.axis('equal')
        plt.tight_layout()
        plt.show()
    
    def show_influential_words(self, top_n=10):
        """Display top influential words based on TF-IDF scores"""
        if self.current_article is None:
            print("Please analyze an article first using analyze_article(url)")
            return
            
        plt.figure(figsize=(12, 8))
        feature_names = self.tfidf_vectorizer.get_feature_names_out()
        tfidf_scores = self.vectorized_text.toarray()[0]
        
        # Get top features
        top_indices = tfidf_scores.argsort()[-top_n:][::-1]
        top_words = [feature_names[i] for i in top_indices if tfidf_scores[i] > 0]
        top_scores = [tfidf_scores[i] for i in top_indices if tfidf_scores[i] > 0]
        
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
    
    def show_article_metrics(self):
        """Display article text analysis metrics"""
        if self.current_article is None:
            print("Please analyze an article first using analyze_article(url)")
            return
            
        plt.figure(figsize=(10, 6))
        text_length = len(self.current_article.text)
        word_count = len(self.current_article.text.split())
        title_length = len(self.current_article.title)
        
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
    
    def show_uncertainty_level(self):
        """Display uncertainty level indicator"""
        if self.current_article is None:
            print("Please analyze an article first using analyze_article(url)")
            return
            
        # Determine uncertainty
        if self.current_confidence < 0.7:
            uncertainty_level = "HIGH"
        elif self.current_confidence < 0.85:
            uncertainty_level = "MEDIUM"
        else:
            uncertainty_level = "LOW"
        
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
        plt.text(current_level_idx, 0.5, f'{self.current_confidence:.1%}', 
                ha='center', va='center', fontsize=14, fontweight='bold')
        
        plt.tight_layout()
        plt.show()
    
    def show_word_cloud(self):
        """Display word cloud of article content"""
        if self.current_article is None:
            print("Please analyze an article first using analyze_article(url)")
            return
            
        if not WORDCLOUD_AVAILABLE:
            print("WordCloud library not available")
            return
            
        plt.figure(figsize=(12, 8))
        try:
            content = self.current_article.title + " " + self.current_article.text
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
    
    def show_summary(self):
        """Display detailed text summary of analysis"""
        if self.current_article is None:
            print("Please analyze an article first using analyze_article(url)")
            return
            
        result = "REAL" if self.current_prediction == 1 else "FAKE"
        
        # Determine uncertainty
        if self.current_confidence < 0.7:
            uncertainty_level = "HIGH"
            classification = f"UNCERTAIN (likely {result})"
        elif self.current_confidence < 0.85:
            uncertainty_level = "MEDIUM"
            classification = result
        else:
            uncertainty_level = "LOW"
            classification = result
        
        print(f"\n{'='*60}")
        print(f"ARTICLE TITLE: {self.current_article.title}")
        print(f"{'='*60}")
        print(f"CLASSIFICATION: {classification}")
        print(f"CONFIDENCE: {self.current_confidence:.1%}")
        print(f"UNCERTAINTY LEVEL: {uncertainty_level}")
        print(f"PROBABILITIES - FAKE: {self.current_probabilities[0]:.1%}, REAL: {self.current_probabilities[1]:.1%}")
        print(f"{'='*60}")
        
        # Show top words
        feature_names = self.tfidf_vectorizer.get_feature_names_out()
        tfidf_scores = self.vectorized_text.toarray()[0]
        top_indices = tfidf_scores.argsort()[-5:][::-1]
        top_words = [feature_names[i] for i in top_indices if tfidf_scores[i] > 0]
        top_scores = [tfidf_scores[i] for i in top_indices if tfidf_scores[i] > 0]
        
        if top_words:
            print(f"\nTOP INFLUENTIAL WORDS:")
            for i, (word, score) in enumerate(zip(top_words, top_scores)):
                print(f"  {i+1}. {word}: {score:.4f}")
        
        # Show metrics
        text_length = len(self.current_article.text)
        word_count = len(self.current_article.text.split())
        title_length = len(self.current_article.title)
        
        print(f"\nARTICLE METRICS:")
        print(f"  Text Length: {text_length:,} characters")
        print(f"  Word Count: {word_count:,} words")
        print(f"  Title Length: {title_length:,} characters")
    
    def show_all_visualizations(self):
        """Display all visualizations at once"""
        if self.current_article is None:
            print("Please analyze an article first using analyze_article(url)")
            return
            
        self.show_confidence_gauge()
        self.show_probability_distribution()
        self.show_influential_words()
        self.show_article_metrics()
        self.show_uncertainty_level()
        self.show_word_cloud()
        self.show_summary()
    
    def show_sequential_visualizations(self):
        """Display all visualizations sequentially (one at a time)"""
        if self.current_article is None:
            print("Please analyze an article first using analyze_article(url)")
            return
            
        print("Showing visualizations sequentially. Close each plot to continue.")
        
        visualizations = [
            ("Confidence Gauge", self.show_confidence_gauge),
            ("Probability Distribution", self.show_probability_distribution),
            ("Influential Words", self.show_influential_words),
            ("Article Metrics", self.show_article_metrics),
            ("Uncertainty Level", self.show_uncertainty_level),
            ("Word Cloud", self.show_word_cloud),
            ("Text Summary", self.show_summary)
        ]
        
        for i, (name, func) in enumerate(visualizations, 1):
            print(f"[{i}/{len(visualizations)}] Showing {name}...")
            func()
