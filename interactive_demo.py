from visualizations import NewsAnalyzer

def interactive_demo():
    """Interactive demo with menu-driven visualization selection"""
    
    analyzer = NewsAnalyzer()
    
    print("=" * 60)
    print("FAKE NEWS DETECTOR - INTERACTIVE VISUALIZATION DEMO")
    print("=" * 60)
    
    while True:
        print("\nMENU:")
        print("1. Analyze a new article")
        print("2. Show confidence gauge")
        print("3. Show probability distribution")
        print("4. Show influential words")
        print("5. Show article metrics")
        print("6. Show uncertainty level")
        print("7. Show word cloud")
        print("8. Show text summary")
        print("9. Show all visualizations")
        print("0. Exit")
        
        choice = input("\nEnter your choice (0-9): ").strip()
        
        if choice == '0':
            print("Goodbye!")
            break
        elif choice == '1':
            url = input("Enter news article URL: ").strip()
            if url:
                analyzer.analyze_article(url)
            else:
                print("Please enter a valid URL.")
        elif choice == '2':
            analyzer.show_confidence_gauge()
        elif choice == '3':
            analyzer.show_probability_distribution()
        elif choice == '4':
            analyzer.show_influential_words()
        elif choice == '5':
            analyzer.show_article_metrics()
        elif choice == '6':
            analyzer.show_uncertainty_level()
        elif choice == '7':
            analyzer.show_word_cloud()
        elif choice == '8':
            analyzer.show_summary()
        elif choice == '9':
            analyzer.show_all_visualizations()
        else:
            print("Invalid choice. Please try again.")

if __name__ == "__main__":
    interactive_demo()
