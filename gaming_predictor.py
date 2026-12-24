import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

# 1. Create a realistic 1,000-match gaming dataset (early-game stats at 10 mins)
np.random.seed(42)
matches = 1000
kills_diff = np.random.randint(-15, 16, matches)
gold_diff = kills_diff * 350 + np.random.randint(-1500, 1500, matches)
objectives = np.random.randint(0, 5, matches)

# Determine match winner based on stats + slight real-world randomness
win_score = (
    (kills_diff * 0.4)
    + (gold_diff / 1000)
    + (objectives * 1.2)
    + np.random.normal(0, 2, matches)
)
won_match = (win_score > 2.5).astype(int)  # 1 = Win, 0 = Loss

df = pd.DataFrame({
    "kills_diff": kills_diff,
    "gold_diff": gold_diff,
    "objectives": objectives,
    "won_match": won_match,
})

print("--- First 5 Matches ---")
print(df.head())

# 2. Split data into Features (X) and Target (y)
X = df.loc[:, ("kills_diff", "gold_diff", "objectives")]
y = df["won_match"]

# 80% for training the AI, 20% for testing how well it learned
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 3. Train the Machine Learning Model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# 4. Check Accuracy
predictions = model.predict(X_test)
accuracy = accuracy_score(y_test, predictions)
print(f"\nModel Accuracy on unseen matches: {accuracy * 100:.1f}%")

# 5. Predict a brand-new live match! (+4 kills, +1800 gold, 2 objectives)
new_match = pd.DataFrame(
    {"kills_diff": (4,), "gold_diff": (1800,), "objectives": (2,)}
)
win_prob = model.predict_proba(new_match)[0][1]
print(f"Predicted Win Probability for your live match: {win_prob * 100:.1f}%")
