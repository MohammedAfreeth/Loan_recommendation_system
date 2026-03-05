import pandas as pd
import pickle
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier

# Load dataset
data = pd.read_csv("loan_data.csv")

# Drop unnecessary column
data.drop("Loan_ID", axis=1, inplace=True)

# Handle missing values
data.ffill(inplace=True)
data["Dependents"] = data["Dependents"].replace("3+", 3).astype(int)

# Encode categorical columns
le_dict = {}
categorical_cols = [
    "Gender", "Married", "Education",
    "Self_Employed", "Property_Area"
]

for col in categorical_cols:
    le = LabelEncoder()
    data[col] = le.fit_transform(data[col])
    le_dict[col] = le

# Encode target
data["Loan_Status"] = data["Loan_Status"].map({"Y": 1, "N": 0})

# ✅ FINAL FEATURE SET (Includes LoanAmount for better sensitivity)
feature_cols = [
    "Gender", "Married", "Dependents", "Education", "Self_Employed",
    "ApplicantIncome", "CoapplicantIncome", "LoanAmount",
    "Loan_Amount_Term", "Credit_History", "Property_Area"
]

X = data[feature_cols]
y = data["Loan_Status"]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = RandomForestClassifier(
    n_estimators=300,
    max_depth=12,
    random_state=42
)

model.fit(X_train, y_train)

# Save model and encoders
pickle.dump(model, open("loan_model.pkl", "wb"))
pickle.dump(le_dict, open("le_dict.pkl", "wb"))

print("✅ Loan Approval Model Trained Successfully")
