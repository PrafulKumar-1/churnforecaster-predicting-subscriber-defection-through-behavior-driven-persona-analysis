import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

# Generate synthetic customer data
np.random.seed(42)
n_samples = 1000

data = {
    'CustomerID': range(1, n_samples + 1),
    'Age': np.random.randint(18, 70, n_samples),
    'SubscriptionLengthMonths': np.random.randint(1, 36, n_samples),
    'MonthlyBill': np.random.uniform(20, 100, n_samples),
    'TotalUsageGB': np.random.randint(10, 200, n_samples),
    'SupportTickets': np.random.randint(0, 5, n_samples),
    'AccountManagerContact': np.random.choice([0, 1], n_samples, p=[0.7, 0.3]),
    'PaymentMethod': np.random.choice(['Credit Card', 'Electronic Check', 'Mailed Check'], n_samples),
    'Churn': np.random.choice([0, 1], n_samples, p=[0.8, 0.2])  # 20% churn rate
}

df = pd.DataFrame(data)

# Preprocessing
label_encoder = LabelEncoder()
df['PaymentMethod'] = label_encoder.fit_transform(df['PaymentMethod'])

X = df.drop(['CustomerID', 'Churn'], axis=1)
y = df['Churn']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Model Training (Logistic Regression)
model = LogisticRegression(random_state=42)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

# Model Evaluation
print("Logistic Regression Results:")
print(classification_report(y_test, y_pred))
print("Accuracy:", accuracy_score(y_test, y_pred))
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt='d')
plt.title('Confusion Matrix - Logistic Regression')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.show()

# Model Training (Random Forest)
rf_model = RandomForestClassifier(random_state=42)
rf_model.fit(X_train, y_train)
rf_y_pred = rf_model.predict(X_test)

# Model Evaluation (Random Forest)
print("\nRandom Forest Results:")
print(classification_report(y_test, rf_y_pred))
print("Accuracy:", accuracy_score(y_test, rf_y_pred))
cm_rf = confusion_matrix(y_test, rf_y_pred)
sns.heatmap(cm_rf, annot=True, fmt='d')
plt.title('Confusion Matrix - Random Forest')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.show()

# Feature Importance (Random Forest)
feature_importances = rf_model.feature_importances_
feature_names = X.columns
importance_df = pd.DataFrame({'Feature': feature_names, 'Importance': feature_importances})
importance_df = importance_df.sort_values('Importance', ascending=False)
print("\nFeature Importance (Random Forest):")
print(importance_df)

# Persona Analysis (Simple Example based on two features)
df['Usage_Category'] = pd.cut(df['TotalUsageGB'], bins=[0, 50, 100, 200], labels=['Low', 'Medium', 'High'])
df['Bill_Category'] = pd.cut(df['MonthlyBill'], bins=[0, 40, 70, 100], labels=['Low', 'Medium', 'High'])

persona_churn_rate = df.groupby(['Usage_Category', 'Bill_Category'])['Churn'].mean().reset_index()
print("\nPersona Churn Rate:")
print(persona_churn_rate)