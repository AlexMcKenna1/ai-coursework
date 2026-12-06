"""
Hinger Project
Coursework 001 for: CMP-6058A Artificial Intelligence

File to implement task 7, including training, tuning and comparison of three different classifiers:
K-Nearest neighbours, Decision Tree and a Multilayer Perceptron network (MLP).

@author: <B07> (100174060, 100475742, 100464504, 100481021)
@date:   26/11/2026
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import time
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.tree import DecisionTreeClassifier
from sklearn.pipeline import Pipeline
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import (train_test_split, StratifiedKFold,
                                     cross_val_score, GridSearchCV)
from sklearn.metrics import (accuracy_score, f1_score, classification_report,
                             ConfusionMatrixDisplay)
import joblib
from knn import KNN


# constant values
DATA_FILE = "features.csv"
SEED = 100
# training split 70:30
TEST_SIZE = 0.3


class KNNWrapper(BaseEstimator, ClassifierMixin):
    """KNN Wrapper class to convert numpy inputs to regular lists"""

    def __init__(self, k=3, metric="euclidean"):
        self.k = k
        self.metric = metric

    def fit(self, training_data, class_labels):
        """Run fit function with converted values"""
        self.classes_ = np.unique(class_labels)
        self.model_ = KNN(k=self.k, metric=self.metric)
        self.model_.fit(np.asarray(training_data).tolist(), list(class_labels))
        return self

    def predict(self, X):
        """Run predict function with converted values"""
        return np.array(self.model_.predict(np.asarray(X).tolist()))


def get_models():
    """Function to return model name in the format {model name: (model, parameter grid) for
       each of the models used (knn, decision tree and MLP)"""

    # KNN model as imported from knn.py using wrapper class
    model_dict = {"KNN": (
        KNNWrapper(),
        {"k": [1, 3, 5, 7, 11],
         "metric": ["euclidean", "manhattan"]},
    ),
    # Decision tree model, compares Gini vs entropy
    "Decision Tree": (
        DecisionTreeClassifier(random_state=SEED),
        {"criterion": ["gini", "entropy"],
         "max_depth": [5, 10, 15, 20, None]},
    ),
    # MLP model
    "MLP": (
        Pipeline([("scaler", StandardScaler()),
                  ("mlp", MLPClassifier(max_iter=2000, random_state=SEED))]),
        {"mlp__hidden_layer_sizes": [(50,), (100,), (100, 50)],
         "mlp__activation": ["logistic", "relu"]},
        )
    }

    return model_dict


def load_and_split_data():
    """Function to load the data features in a 70/30 train/test split.
    Returns training features, test features, training labels, test labels and a list of feature column names.

    A 70/30 split has been chosen due to the dataset's relatively small size of roughly 1000 rows.
    This split allows each letter to have about 12 images to test on. All tuning uses 5-fold CV on the
    training set only. """

    df = pd.read_csv(DATA_FILE)
    features = df.drop(columns=["label", "label_num"])
    labels = df["label"]

    features_train, features_test, labels_train, labels_test = train_test_split(
        features, labels, test_size=TEST_SIZE, stratify=labels, random_state=SEED)

    print(f"Dataset: {len(df)} rows, {features.shape[1]} features, {labels.nunique()} classes")
    print(f"Training set: {len(features_train)} rows | Test set: {len(features_test)} rows\n")
    return features_train, features_test, labels_train, labels_test, list(features.columns)


def tune_model(name, model, grid, feature_train, label_train, cv):
    """Function to create baseline settings and tune with 5-fold cross validation.
    GridSearchVC is used to fit the best settings on the training set.
    Returns a dictionary in the form {baseline score, fitted grid, time taken to tune}"""

    print("Model: " + name)
    # create baseline score
    baseline = cross_val_score(model, feature_train, label_train, cv=cv,
                               scoring="accuracy").mean()
    print(f"Default settings - 5-fold CV accuracy: {baseline:.4f}")

    # measure time taken to tune
    start = time.time()
    # use GridSearch to identify best training parameters
    search = GridSearchCV(model, grid, cv=cv, scoring="accuracy", refit=True)
    search.fit(feature_train, label_train)
    tune_time = time.time() - start

    print(f"Best settings: {search.best_params_}")
    print(f"Best 5-fold CV accuracy: {search.best_score_:.4f}")
    print(f"tuning took {tune_time:.1f}s\n")

    return {"baseline": baseline, "search": search, "tune_time": tune_time}


def evaluate_on_test(name, model, X_test, y_test):
    """Function to evaluate the retrained model on the test set.
    Returns a dictionary in the form {accuracy, macro f1, predict time, predicted labels per letter"""

    # measure time taken to evaluate
    start = time.time()
    y_pred = model.predict(X_test)
    predict_time = time.time() - start

    # accuracy calculated by correct predictions / total predictions
    accuracy = accuracy_score(y_test, y_pred)
    # F1 score calculated individually per letter then averaged
    macro_f1 = f1_score(y_test, y_pred, average="macro")
    print(f"Model: " + name)
    print(f"Accuracy: {accuracy:.4f}, Macro F1: {macro_f1:.4f}")
    print(f"prediction time: {predict_time:.3f}s")
    print(classification_report(y_test, y_pred, zero_division=0))
    return {"accuracy": accuracy, "macro_f1": macro_f1,
            "predict_time": predict_time, "y_pred": y_pred}


def save_model(model, feature_columns, filename):
    """Function to save a model with correct feature column order"""

    # extract knn object from the wrapper
    if isinstance(model, KNNWrapper):
        model = model.model_

    # save the trained model
    with open(filename, "wb") as file:
        joblib.dump({"model": model, "feature_columns": feature_columns}, file)
    print(f"Saved {filename}")


# functions to plot graphs
def plot_knn_grid(search):
    """Function to plot a bar chart showing CV accuracy for every metric combination."""

    # retrieve results
    results = pd.DataFrame(search.cv_results_)
    # create pd table for chart
    table = results.pivot(index="param_k", columns="param_metric",
                          values="mean_test_score")
    table.plot(kind="bar")
    plt.title("kNN: 5-fold CV accuracy by k and distance metric")
    plt.xlabel("k")
    plt.ylabel("Mean CV accuracy")
    plt.ylim(table.values.min() - 0.05, 1.0)
    plt.legend(title="Metric")
    plt.tight_layout()
    plt.savefig("knn_tuning.png")
    plt.show()


def plot_default_vs_tuned(summary):
    """Function to plot a grouped bar chart showing difference between default CV, tuned CV and
    test accuracy for each model."""

    # create bar types
    summary[["Default CV acc", "Tuned CV acc", "Test acc"]].plot(kind="bar")
    plt.title("Default vs tuned vs test accuracy")
    plt.ylabel("Accuracy")
    plt.ylim(0.5, 1.0)
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig("model_comparison.png")
    plt.show()


def plot_confusion_matrix(name, y_test, y_pred):
    """Function to plot confusion matrix of passed model"""
    disp = ConfusionMatrixDisplay.from_predictions(
        y_test, y_pred, xticks_rotation="vertical", colorbar=False)
    disp.figure_.set_size_inches(10, 10)
    disp.ax_.set_title(f"Confusion matrix: {name} (test set)")
    plt.tight_layout()
    plt.savefig("confusion_matrix.png")
    plt.show()


def main():
    """Main function to run task 7: splits data, tunes, tests and saves each model.
    Then, each model is compared and the results are plotted onto graphs."""

    # load and split data
    features_train, features_test, labels_train, labels_test, feature_columns = load_and_split_data()

    # the use same fold for each model to ensure fair comparison
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    # create results dictionary
    results = {}
    for name, (model, grid) in get_models().items():
        # retrieve tuned results
        tuned = tune_model(name, model, grid, features_train, labels_train, cv)
        # identify best model
        best_model = tuned["search"].best_estimator_
        # evaluate best model on test set
        tested = evaluate_on_test(name, best_model, features_test, labels_test)
        # save model using joblib
        save_model(best_model, feature_columns,
                   name.lower().replace(" ", "_") + ".joblib")
        # append results
        results[name] = {**tuned, **tested}

    # create pandas comparison table that iterates through each model
    summary = pd.DataFrame({
        name: {"Default CV acc": r["baseline"],
               "Tuned CV acc": r["search"].best_score_,
               "Test acc": r["accuracy"],
               "Test macro F1": r["macro_f1"],
               "Tuning time (s)": r["tune_time"],
               "Prediction time (s)": r["predict_time"],
               "Best settings": r["search"].best_params_}
        for name, r in results.items()
    }).T
    print("Model Comparison")
    print(summary.to_string())
    # create csv file of results to ensure they are stored
    summary.to_csv("model_comparison.csv")

    # the final model is chosen on CV accuracy, not test accuracy,
    # so the test set does not influence any decision
    best_name = None
    best_score = -1
    for name in results:
        score = results[name]["search"].best_score_
        if score > best_score:
            best_score = score
            best_name = name

    print(f"\nBest model (by CV accuracy): {best_name}")
    save_model(results[best_name]["search"].best_estimator_, feature_columns,
               "best_model.joblib")

    plot_knn_grid(results["KNN"]["search"])
    plot_default_vs_tuned(summary)
    plot_confusion_matrix(best_name, labels_test, results[best_name]["y_pred"])


if __name__ == "__main__":
    main()
