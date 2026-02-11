from flask import Flask, render_template
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

app = Flask(__name__)

# Load the dataset
df = pd.read_csv('bot_dataset.csv')

# Separate the features and target variable
X = df.iloc[:, :-1].values
y = df.iloc[:, -1].values

# Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Create a Random Forest classifier with desired parameters
rf_classifier = RandomForestClassifier(n_estimators=100, random_state=42)

# Train the Random Forest classifier
rf_classifier.fit(X_train, y_train)

# Make predictions on the test set
y_pred = rf_classifier.predict(X_test)

# Evaluate the accuracy of the model
accuracy = accuracy_score(y_test, y_pred)
print(f"Accuracy: {accuracy}")

# Save the trained Random Forest classifier
joblib.dump(rf_classifier, 'random_forest_model.pkl')

# Load the random forest model
model = joblib.load('random_forest_model.pkl')

@app.route('/')
def home():
    # Load the feed data
    feed_data = pd.read_csv('feed.csv')

    # Prepare the data for prediction
    X_feed = feed_data[['Humidity', 'Temperature', 'LightIntensity']].values

    # Make predictions using the loaded random forest model
    predictions = model.predict(X_feed)

    # Add predictions to the feed data
    feed_data['prediction'] = predictions

    # Render the template with the feed data and predictions
    return render_template('index.html', data=feed_data.to_dict('records'))

if __name__ == '__main__':
    app.run()
