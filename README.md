# SMS Spam Detection — Text Classification (98.4% accuracy)

SMS spam detection using TF-IDF and classical classifiers on the SMS Spam Collection dataset (5,574 messages), achieving 98.4% accuracy with LinearSVC.

## What I Built
A spam classification pipeline: text cleaning → TF-IDF vectorisation (unigrams + bigrams) → trained and compared Naive Bayes, Logistic Regression, LinearSVC, and Random Forest. Evaluated with precision, recall, and F1 to account for class imbalance (86:14 ham:spam).

## What I Learned
- Why TF-IDF outperforms raw counts: IDF downweights common words (the, is), amplifying discriminative spam terms (FREE, WIN, CLAIM)
- Class imbalance: 86% ham → accuracy is misleading. Precision/recall/F1 on the minority spam class is the real metric
- Bigrams capture phrases like 'free prize' that unigrams miss
- LinearSVC: fast linear SVM — ideal for high-dimensional sparse text features (TF-IDF matrices)

## Skills & Tools Used
`Python` `scikit-learn` `pandas` `NLTK` `nlp` `tf-idf` `spam-detection` `text-classification`

## Results
- Naive Bayes: 97.8% accuracy, spam F1=0.93
- Logistic Regression: 97.7%, spam F1=0.94
- LinearSVC: 98.4%, spam F1=0.96

## Real-World Applicability
Email and SMS spam filters are the most widely deployed NLP application in the world. This pipeline architecture (TF-IDF + linear classifier) is still used in production for low-latency high-throughput filtering.

## How to Run
```bash
pip install -r requirements.txt
python Lab_5.py
```
