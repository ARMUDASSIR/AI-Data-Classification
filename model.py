

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report

# Load Dataset
iris = load_iris()

X = iris.data
y = iris.target

# Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Create Model
model = DecisionTreeClassifier(random_state=42)

# Train Model
model.fit(X_train, y_train)

# Prediction
predictions = model.predict(X_test)

# Accuracy
accuracy = accuracy_score(y_test, predictions)

print("=" * 40)
print("AI DATA CLASSIFICATION PROJECT")
print("=" * 40)

print(f"\nAccuracy : {accuracy * 100:.2f}%")

print("\nClassification Report\n")
print(classification_report(
    y_test,
    predictions,
    target_names=iris.target_names
))

# Predict New Flower

print("=" * 40)
print("Predict Your Own Flower")
print("=" * 40)

sepal_length = float(input("Sepal Length: "))
sepal_width = float(input("Sepal Width : "))
petal_length = float(input("Petal Length: "))
petal_width = float(input("Petal Width : "))

new_data = [[
    sepal_length,
    sepal_width,
    petal_length,
    petal_width
]]

prediction = model.predict(new_data)

flower = iris.target_names[prediction[0]]

print("\nPredicted Flower :", flower)