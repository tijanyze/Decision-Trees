# Code: Complete Functional Model
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.tree import plot_tree
import matplotlib.pyplot as plt

# Load dataset
df = pd.read_csv("Titanic-Dataset.csv")
print(df.head())
print(df.info())


# features selecton
features = ["Pclass", "Sex", "Age", "Fare"]
target = "Survived"


# Data cleaning
df["Age"].fillna(df["Age"].median(), inplace=True)
df["Sex"] = df["Sex"].map({"male": 0, "female": 1})


# Define X and y
X = df[features]
y = df[target]


# Train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


# Model choice & complexity control
model = DecisionTreeClassifier(
    criterion="gini",
    max_depth=4,
    min_samples_split=10,
    min_samples_leaf=5,
    random_state=42
)


# Train model
model.fit(X_train, y_train)


# Prediction
y_pred = model.predict(X_test)


# Evaluation
print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))


# Tree visualization
plt.figure(figsize=(20,10))
plot_tree(model, feature_names=features, class_names=["No", "Yes"], filled=True)
plt.show()


# Feature importance
pd.Series(model.feature_importances_, index=features).sort_values(ascending=False)


# Overfitting check
print("Train score:", model.score(X_train, y_train))
print("Test score:", model.score(X_test, y_test))


