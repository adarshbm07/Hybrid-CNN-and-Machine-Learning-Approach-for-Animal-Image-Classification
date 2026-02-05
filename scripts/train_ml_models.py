import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

# -------- SETTINGS --------
# FEATURES_PATH = "features/cnn_features_basic.csv"
FEATURES_PATH = "features/cnn_features_deeper.csv"

print("Loading CNN feature dataset...")
df = pd.read_csv(FEATURES_PATH)

X = df.drop("label", axis=1)
y = df["label"]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Feature scaling
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# ---------------- KNN ----------------
print("\nTraining KNN...")
knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_train, y_train)
knn_pred = knn.predict(X_test)
knn_acc = accuracy_score(y_test, knn_pred)
print("KNN Accuracy:", knn_acc)

# ---------------- Random Forest ----------------
print("\nTraining Random Forest...")
rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)
rf_pred = rf.predict(X_test)
rf_acc = accuracy_score(y_test, rf_pred)
print("Random Forest Accuracy:", rf_acc)

# ---------------- SVM ----------------
print("\nTraining SVM...")
svm = SVC(kernel='rbf')
svm.fit(X_train, y_train)
svm_pred = svm.predict(X_test)
svm_acc = accuracy_score(y_test, svm_pred)
print("SVM Accuracy:", svm_acc)

# ---------------- CONFUSION MATRIX ----------------
print("\nClassification Report (SVM):")
print(classification_report(y_test, svm_pred, target_names=["Lion", "Tiger"]))

cm = confusion_matrix(y_test, svm_pred)

plt.figure(figsize=(5,5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=["Lion", "Tiger"],
            yticklabels=["Lion", "Tiger"])
plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.title("Confusion Matrix - Lion vs Tiger (SVM)")
plt.tight_layout()
plt.show()

# ---------------- ML MODEL ACCURACY GRAPH ----------------
models = ['KNN', 'Random Forest', 'SVM']
accuracies = [knn_acc, rf_acc, svm_acc]

plt.figure(figsize=(6,4))
plt.bar(models, accuracies, color='skyblue')
plt.ylim(0.8, 1.0)
plt.title('ML Model Accuracy Using CNN Features')
plt.ylabel('Accuracy')
plt.show()

# ---------------- CNN vs CNN+ML GRAPH ----------------
cnn_val_acc = 0.9565   # Put your CNN validation accuracy here

best_ml_acc = max(accuracies)

plt.figure(figsize=(6,4))
plt.bar(['Original CNN', 'CNN + ML (Best Model)'],
        [cnn_val_acc, best_ml_acc],
        color=['orange', 'green'])
plt.ylim(0.8, 1.0)
plt.title('Original CNN vs CNN + ML Model Accuracy')
plt.ylabel('Accuracy')
plt.show()
