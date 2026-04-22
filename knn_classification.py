import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score

# Load the dataset
data = pd.read_csv('Iris.csv')

# Drop the 'Id' column as it's not useful for prediction
data = data.drop('Id', axis=1)

# Separate features (X) and target (y)
X = data.drop('Species', axis=1)
y = data['Species']

# Split the dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Standardize the features
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Hyperparameters to test
neighbors_list = [3, 5, 7, 9]

print(f"{'n_neighbors':<12} | {'Accuracy':<10} | {'Precision':<10} | {'Recall':<10}")
print("-" * 50)

for n in neighbors_list:
    # Initialize the KNN classifier
    knn = KNeighborsClassifier(n_neighbors=n)
    
    # Train the model
    knn.fit(X_train, y_train)
    
    # Make predictions on the test set
    y_pred = knn.predict(X_test)
    
    # Calculate metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, average='weighted')
    recall = recall_score(y_test, y_pred, average='weighted')
    
    # Display the results
    print(f"{n:<12} | {accuracy:.4f}     | {precision:.4f}     | {recall:.4f}")

