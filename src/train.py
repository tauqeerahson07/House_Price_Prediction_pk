import pandas as pd
import yaml
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import joblib
import json
import os


# Ensure the 'model/' and 'metrics/' directories exist
os.makedirs('model', exist_ok=True)
os.makedirs('metrics', exist_ok=True)

# Load parameters
params = yaml.safe_load(open('params.yaml'))

# Load dataset
df = pd.read_csv('data/zameen-updated.csv')

# Prepare data
df = df.drop(columns=['page_url'])
X, y = df.drop('price', axis=1), df['price']
categorical_columns = X.select_dtypes(include=['object']).columns.to_list()
print("Categorical columns:", categorical_columns)

X = pd.get_dummies(X, columns=categorical_columns, drop_first=True)
print("Features after encoding:", X.columns.tolist())

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=params['split']['test_size'], random_state=params['train']['random_state']
)

# Initialize the model with warm_start=True
model = RandomForestRegressor(
    n_estimators=1,  # Start with 1 tree
    warm_start=True,  # Allow incremental training
    random_state=params['train']['random_state'],
    n_jobs=-1,
    verbose=1
)

# Early stopping parameters
n_estimators = params['train']['n_estimators']
patience = 5  # Number of trees to wait for improvement
best_r2 = -float('inf')  # Initialize the best R² score
no_improvement_count = 0  # Counter for early stopping

# Train incrementally
for i in range(1, n_estimators + 1):
    model.n_estimators = i  # Incrementally add one tree
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    score = r2_score(y_test, preds)
    print(f"Progress: {i}/{n_estimators} trees, R² score: {score:.3f}")

    # Check for improvement
    if score > best_r2:
        best_r2 = score
        no_improvement_count = 0  # Reset the counter
    else:
        no_improvement_count += 1

    # Early stopping condition
    if no_improvement_count >= patience:
        print(f"Early stopping triggered after {i} trees. Best R² score: {best_r2:.3f}")
        break

# Final evaluation
mse = mean_squared_error(y_test, preds)
mae = mean_absolute_error(y_test, preds)
r2 = r2_score(y_test, preds)

# Save model
joblib.dump(model, 'model/model.pkl')

# Save metrics
json.dump({'mse': mse, 'mae': mae, 'r2': r2}, open('metrics/eval.json', 'w+'))