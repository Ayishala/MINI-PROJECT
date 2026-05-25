import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.model_selection import cross_val_score
import joblib

df = pd.read_csv('dataset.csv')
X = df['text']
y = df['label']

pipeline = Pipeline([
    ('tfidf', TfidfVectorizer(stop_words='english', ngram_range=(1, 2))),
    ('clf', LogisticRegression(max_iter=1000)),
])

scores = cross_val_score(pipeline, X, y, cv=5, scoring='accuracy')
print(f"Cross-validation accuracy: {scores.mean() * 100:.2f}% (+/- {scores.std() * 100:.2f}%)")

pipeline.fit(X, y)
joblib.dump(pipeline, 'sentiment_model')
print("Model saved as 'sentiment_model'")
