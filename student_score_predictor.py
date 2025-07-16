import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

# Load dataset
url = "http://bit.ly/w-data"
data = pd.read_csv(url)

# Display first few rows
print("Sample Data:\n", data.head())

# Split into inputs (X) and outputs (y)
X = data[['Hours']]
y = data['Scores']

# Split into training and test sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Create and train model
model = LinearRegression()
model.fit(X_train, y_train)

# Predict
predicted_scores = model.predict(X_test)

# Show actual vs predicted
df = pd.DataFrame({'Actual': y_test, 'Predicted': predicted_scores})
print("\nActual vs Predicted:\n", df)

# Visualize
plt.scatter(X, y, color='blue', label='Actual Scores')
plt.plot(X, model.predict(X), color='red', label='Regression Line')
plt.title('Hours vs Scores')
plt.xlabel('Hours Studied')
plt.ylabel('Score')
plt.legend()
plt.show()

# Predict custom input
hours = float(input("Enter study hours: "))
predicted = model.predict([[hours]])
print(f"Predicted Score for {hours} hours: {predicted[0]:.2f}")
