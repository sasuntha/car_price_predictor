import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import pickle
import warnings
warnings.filterwarnings('ignore')

# Load dataset
url = r"C:\Users\User\Pictures\dataset\car_price_dataset.csv"
df = pd.read_csv(url)

# --- Preprocessing ---
def preprocess_data(df):
    # Drop unnecessary columns
    df = df.drop(columns=['Unnamed: 0', 'Town', 'Condition'])
    
    # Convert Date to timestamp
    df['Date'] = pd.to_datetime(df['Date'], errors='coerce')
    if df['Date'].isnull().any():
        print("⚠️ Warning: Some dates could not be parsed.")
    df['Date'] = df['Date'].view('int64') // 10**9  # UNIX timestamp
    
    # Binary feature encoding
    binary_mappings = {
        'Gear': 'automatic',
        'Fuel Type': 'petrol',
        'Leasing': 'leasing available',
        'AIR CONDITION': 'available',
        'POWER STEERING': 'available',
        'POWER MIRROR': 'available',
        'POWER WINDOW': 'available',
    }
    for col, positive_value in binary_mappings.items():
        df[col] = df[col].astype(str).str.strip().str.lower() == positive_value
        df[col] = df[col].astype(int)

    # Consolidate brands
    top_brands = ['TOYOTA', 'NISSAN', 'SUZUKI', 'MITSUBISHI', 'KIA', 'HYUNDAI', 'AUDI', 'BMW']
    df['Brand'] = df['Brand'].apply(lambda x: x if x in top_brands else 'OTHER')

    # Feature engineering
    current_year = pd.Timestamp.now().year
    df['Car_Age'] = current_year - df['YOM']
    df['Mileage_per_Year'] = df['Millage(KM)'] / (df['Car_Age'] + 1)  # Avoid division by zero

    # Convert Price from lakhs to LKR (if needed)
    df['Price'] = df['Price'] * 100_000

    # Remove unrealistic prices
    df = df[(df['Price'] >= 300_000) & (df['Price'] <= 30_000_000)]

    # Drop rows with remaining NaN
    df = df.dropna()

    print(f"✅ Data shape after preprocessing: {df.shape}")
    return df

df = preprocess_data(df)

# --- Features & Target ---
X = df.drop('Price', axis=1)  # Keep 'Model' in X
y = df['Price']

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# --- Preprocessing pipeline ---
numeric_features = ['YOM', 'Engine (cc)', 'Millage(KM)', 'Date', 'Car_Age', 'Mileage_per_Year']
numeric_transformer = Pipeline(steps=[('scaler', StandardScaler())])

categorical_features = ['Brand', 'Model']  # Include Model here
categorical_transformer = Pipeline(steps=[('onehot', OneHotEncoder(handle_unknown='ignore'))])

preprocessor = ColumnTransformer([
    ('num', numeric_transformer, numeric_features),
    ('cat', categorical_transformer, categorical_features)
])

# --- Model pipeline ---
model = Pipeline([
    ('preprocessor', preprocessor),
    ('regressor', RandomForestRegressor(random_state=42))
])

# --- Hyperparameter tuning ---
param_grid = {
    'regressor__n_estimators': [100, 200],
    'regressor__max_depth': [None, 10, 20],
    'regressor__min_samples_split': [2, 5]
}

grid_search = GridSearchCV(model, param_grid, cv=3, scoring='r2', n_jobs=-1)
grid_search.fit(X_train, y_train)

best_model = grid_search.best_estimator_

# --- Evaluate ---
y_pred = best_model.predict(X_test)
print("\n📊 Model Evaluation:")
print(f"R² Score: {r2_score(y_test, y_pred):.4f}")
print(f"MAE: {mean_absolute_error(y_test, y_pred):,.0f} LKR")
print(f"RMSE: {np.sqrt(mean_squared_error(y_test, y_pred)):,.0f} LKR")

# --- Save model ---
with open("sri_lanka_car_price_predictor.pkl", "wb") as f:
    pickle.dump(best_model, f)

print("\n✅ Model trained and saved as sri_lanka_car_price_predictor.pkl")

# --- Example: Prediction using the trained model ---
def predict_price(input_df):
    # input_df should have same columns as X (including 'Model' and 'Brand')
    return best_model.predict(input_df)

# Example usage:
# sample = X_test.iloc[:3]  # take first 3 rows
# predicted_prices = predict_price(sample)
# print(predicted_prices)
