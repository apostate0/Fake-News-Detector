# Development Plan: Real-Time Fake News Detector (CET313)

## 1. Project Overview
This project involves developing an AI-powered prototype to classify news articles as "Real" or "Fake." This aligns with the **CET313: Artificial Intelligence** module requirements for a functional intelligent prototype, evaluative report, and portfolio of evidence.

### Learning Outcomes (LOs) Alignment
*   **LO1 (Comprehension):** Implementation of machine learning techniques (TF-IDF, PassiveAggressiveClassifier) for text classification.
*   **LO2 (Contemporary Developments):** Research into the current state of fake news detection and AI ethics.
*   **LO3 (Problem Assessment):** Critical evaluation of dataset suitability and model performance for real-world scenarios.

## 2. Deliverables (Weighted 100%)
1.  **Task 1: AI Prototype (40%)** - Functional Jupyter Notebook (`.ipynb`) with data cleaning, model training, and prediction logic.
2.  **Task 2: Evaluative Report (40%)** - Comprehensive documentation including Abstract, Literature Review, Methodology, and Discussion.
3.  **Task 3: Portfolio of Evidence (20%)** - Compilation of weekly workshop labs and practical exercises.

## 3. Technical Stack
*   **Environment:** Jupyter Notebook (Primary submission format)
*   **Language:** Python 3.x
*   **Scraping:** `newspaper3k` or `BeautifulSoup` (for article extraction)
*   **AI/ML:** `scikit-learn` (PassiveAggressiveClassifier / Logistic Regression), `pandas`, `nltk`
*   **Optional UI:** `Gradio` (embedded in notebook for demonstration)

## 4. Implementation Phases

### Phase 1: Research & Literature Review (LO2/LO3)
*   Analyze contemporary AI techniques for text classification.
*   Review ethical implications of automated news moderation.
*   Document selection of the ISOT or WELFake dataset.

### Phase 2: AI Model Development (Task 1)
*   **Preprocessing:** Implement a text cleaning pipeline (removing stopwords, punctuation, lemmatization).
*   **Feature Extraction:** Convert text to numerical data using `TfidfVectorizer`.
*   **Model Training:** Train and evaluate the model (Confusion Matrix, Precision/Recall).
*   **Optimization:** Fine-tune hyperparameters to improve accuracy beyond "baseline" levels.

### Phase 3: Scraping & Integration
*   Implement real-time URL scraping using `newspaper3k`.
*   Integrate the scraping logic with the trained model for "one-click" prediction.
*   Ensure professional commenting and code structure for marking criteria.

### Phase 4: Evaluation & Reporting (Task 2)
*   Document methodology and results.
*   Discuss strengths and weaknesses (e.g., handling clickbait vs. deep-fake text).
*   Perform critical assessment of AI's role in society.

## 5. Ethical & Professional Standards
*   **AI Disclosure:** All AI tools (e.g., ChatGPT/Antigravity) used for drafting or support will be declared in the final report.
*   **Data Ethics:** Ensure compliance with website `robots.txt` during scraping.
*   **Integrity:** All work is submitted as individual effort.

## 6. Timeline (Milestones)
| Date | Milestone | Status |
| :--- | :--- | :--- |
| Dec 20, 2025 | Literature Review & Dataset Finalization | [Planned] |
| Dec 24, 2025 | Initial Model Training & Vectorization | [Planned] |
| Dec 28, 2025 | Functional Scraping + Notebook Integration | [Planned] |
| Dec 30, 2025 | Final Report Draft & Discussion Sections | [Planned] |
| Jan 2, 2026 | **Final Submission (Canvas)** | [Deadline] |