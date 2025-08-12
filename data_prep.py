import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import joblib  # For saving the model

# Load CSV
df = pd.read_csv('Laroo CSV.csv')

# Clean Sale Price: Remove quotes, commas, convert to numeric
df['Sale Price(UGX)'] = df['Sale Price(UGX)'].str.replace('"', '').str.replace(',', '').astype(float)

# Features and target
X = df[['Land Area(sq.mtrs)', 'Land Tenure Type', 'Land Use Type', 'Distance to CBD (km)', 'Distance to Road (km)', 'Amenities count within 1km.']]
y = df['Sale Price(UGX)']

# Handle categorical features (Tenure and Use)
categorical_features = ['Land Tenure Type', 'Land Use Type']
one_hot = OneHotEncoder()
transformer = ColumnTransformer([("one_hot", one_hot, categorical_features)], remainder="passthrough")

# Create pipeline with transformer and model
model = Pipeline([('transformer', transformer), ('regressor', LinearRegression())])

# Split data (80% train, 20% test)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train model
model.fit(X_train, y_train)

# Save model
joblib.dump(model, 'land_model.pkl')

# Optional: Test accuracy
score = model.score(X_test, y_test)
print(f"Model accuracy (R²): {score}")