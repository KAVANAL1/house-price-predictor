import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
import pickle

# Load dataset
df = pd.read_csv("train.csv")

# Select columns
df = df[['Neighborhood', 'GrLivArea', 'FullBath', 'BedroomAbvGr', 'SalePrice']]

# Drop missing values
df = df.dropna()

# Features & target
X = df[['Neighborhood', 'GrLivArea', 'FullBath', 'BedroomAbvGr']]
y = df['SalePrice']

# Handle categorical column
ct = ColumnTransformer(
    transformers=[
        ('encoder', OneHotEncoder(handle_unknown='ignore'), ['Neighborhood'])
    ],
    remainder='passthrough'
)

X = ct.fit_transform(X)

# Train model
model = LinearRegression()
model.fit(X, y)

# Save both model + transformer
with open("model.pkl", "wb") as f:
    pickle.dump((model, ct), f)

print("Model trained successfully!")