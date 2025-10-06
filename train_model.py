# train_model.py
# Optimized Fake News Classification Pipeline: TF-IDF + Metadata + Logistic Regression + GridSearchCV

import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import joblib

# -------------------------
# 1. Load datasets
# -------------------------
fake_df = pd.read_csv("archive/BuzzFeed_fake_news_content.csv") 
real_df = pd.read_csv("archive/BuzzFeed_real_news_content.csv")

# -------------------------
# 2. Fill missing values
# -------------------------
for df in [fake_df, real_df]:
    df['authors'] = df['authors'].fillna("unknown")
    df['source'] = df['source'].fillna("unknown")
    df['text'] = df['text'].fillna("")
    df['title'] = df['title'].fillna("")

# -------------------------
# 3. Add labels
# -------------------------
fake_df['label'] = 1
real_df['label'] = 0

# -------------------------
# 4. Combine datasets
# -------------------------
df = pd.concat([fake_df, real_df], axis=0).reset_index(drop=True)

# -------------------------
# 5. Metadata features
# -------------------------
df['text_length'] = df['text'].str.split().apply(len)
df['title_length'] = df['title'].str.split().apply(len)

# -------------------------
# 6. Combined text feature
# -------------------------
df['combined'] = df['title'] + ' ' + df['text'] + ' ' + df['authors'] + ' ' + df['source']

# -------------------------
# 7. Features and target
# -------------------------
X = df[['combined', 'source', 'text_length', 'title_length']]
y = df['label']

# -------------------------
# 8. Train/validation split
# -------------------------
X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# -------------------------
# 9. ColumnTransformer
# -------------------------
preprocessor = ColumnTransformer(
    transformers=[
        ('text', TfidfVectorizer(stop_words='english', max_features=10000), 'combined'),
        ('source', OneHotEncoder(handle_unknown='ignore', sparse_output=False), ['source']),
        ('num', 'passthrough', ['text_length', 'title_length'])
    ]
)

# -------------------------
# 10. Pipeline
# -------------------------
pipeline = Pipeline([
    ('prep', preprocessor),
    ('clf', LogisticRegression(max_iter=2000, solver='liblinear', random_state=42, class_weight={0:2,1:1}))
])

# -------------------------
# 11. Hyperparameter grid
# -------------------------
param_grid = {
    'clf__class_weight': [None, 'balanced', {0:2,1:1}, {0:3,1:1}],
    'prep__text__ngram_range': [(1,1), (1,2)],
    'prep__text__max_features': [5000,10000],
    'clf__C': [0.1,1,10],
    'clf__penalty': ['l1','l2']
}

# -------------------------
# 12. GridSearchCV
# -------------------------
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
grid = GridSearchCV(
    pipeline,
    param_grid,
    cv=cv,
    scoring='accuracy',
    n_jobs=-1,
    verbose=1
)

# -------------------------
# 13. Fit model
# -------------------------
print("Starting GridSearchCV training...")
grid.fit(X_train, y_train)

# -------------------------
# 14. Training Results
# -------------------------
print("\n--- Training Results ---")
print("Best Parameters:", grid.best_params_)
print("Best CV Accuracy:", grid.best_score_)

# -------------------------
# 15. Validation evaluation
# -------------------------
y_pred = grid.predict(X_val)
print("\n--- Validation Set Evaluation ---")
print("Validation Accuracy:", accuracy_score(y_val, y_pred))
print("\nClassification Report:")
print(classification_report(y_val, y_pred))
print("\nConfusion Matrix:")
print(confusion_matrix(y_val, y_pred))

# -------------------------
# 16. Save full pipeline
# -------------------------
joblib.dump(grid.best_estimator_, "fake_news_pipeline.pkl")
print("✅ Full pipeline saved as fake_news_pipeline.pkl")


pipeline = joblib.load("fake_news_pipeline.pkl")
print(pipeline)