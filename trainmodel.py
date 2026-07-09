import numpy as np
import pandas as pd
import sklearn
import matplotlib.pyplot as plt
import pickle
import joblib
def train():
    print("Numpy ", np.__version__)
    print("pandas ", pd.__version__)
    print("Sklearn ", sklearn.__version__)
    df = pd.read_csv('Job_Placement_Data.csv')
    df.head()
    df = df.dropna()

    from sklearn.model_selection import train_test_split
    x = df.drop('Placed', axis=1)
    y = df['Placed']
    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)
    param_grid = {
        'n_estimators': [100, 200, 300],
        'max_depth': [None, 10, 20, 10],
        'min_samples_split': [2, 5, 10],
        'min_samples_leaf': [1, 2, 4]
    }
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import GridSearchCV
    # Create a Random Forest classifier
    rf = RandomForestClassifier(random_state=42)
    # Perform grid search with cross-validation
    grid_search = GridSearchCV(estimator=rf, param_grid=param_grid, cv=5, n_jobs=-1, verbose=2)
    grid_search.fit(x_train, y_train)
    # Get the RandomForestClassifier with 100 items
    best_rf = grid_search.best_estimator_
    from sklearn.metrics import classification_report
    # Evaluate the model on the test set
    y_pred = best_rf.predict(x_test)
    print(classification_report(y_test, y_pred))

    joblib.dump(best_rf, "model.pkl")

if __name__ == '__main__':
    train()