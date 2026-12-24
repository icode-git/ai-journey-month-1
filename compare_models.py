import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

# 1. Generate the exact same 1,000-match dataset
np.random.seed(42)
matches = 1000
kills_diff = np.random.randint(-15, 16, matches)
gold_diff = kills_diff * 350 + np.random.randint(-1500, 1500, matches)
objectives = np.random.randint(0, 5, matches)

win_score = (
    (kills_diff * 0.4)
    + (gold_diff / 1000)
    + (objectives * 1.2)
    + np.random.normal(0, 2, matches)
)
won_match = (win_score > 2.5).astype(int)

df = pd.DataFrame({
    "kills_diff": kills_diff,
    "gold_diff": gold_diff,
    "objectives": objectives,
    "won_match": won_match,
})

X = df.loc[:, ("kills_diff", "gold_diff", "objectives")]
y = df["won_match"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 2. Define 4 competing AI models
models = {
    "Random Forest (Baseline)": RandomForestClassifier(n_estimators=100, random_state=42),
    "Gradient Boosting": GradientBoostingClassifier(random_state=42),
    "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression()),
    "Support Vector Machine": make_pipeline(StandardScaler(), SVC(probability=True)),
}

# 3. Train, evaluate, and rank each model
print("--- AI Model Leaderboard ---")
best_name = ""
best_acc = 0.0

for name, clf in models.items():
    clf.fit(X_train, y_train)
    preds = clf.predict(X_test)
    acc = accuracy_score(y_test, preds)
    print(f"{name:<26} | Accuracy: {acc * 100:.2f}%")
    if acc > best_acc:
        best_acc = acc
        best_name = name

print(f"\nWinner: {best_name} ({best_acc * 100:.2f}%)")
