"""
Hinger Project
Coursework 001 for: CMP-6058A Artificial Intelligence

File that implements the K nearest neighbours learning algorithm.

@author: <B07> (100174060, 100475742, 100464504, 100481021)
@date:   21/10/2026
"""

from collections import Counter


def get_minkowski(v1, v2, p):
    """Function to calculate minkowski distance between v1 and v2
       Parameter p represents order of distance, 1 = Manhattan, 2 = Euclidean"""
    minkowski = 0
    for a, b in zip(v1, v2):
        minkowski += abs(a - b) ** p
    return minkowski ** (1 / p)


def get_manhattan(v1, v2):
    """Function to retrieve manhattan distance between v1 and v2"""
    return get_minkowski(v1, v2, 1)


def get_euclidean(v1, v2):
    """Function to retrieve euclidean distance between v1 and v2"""
    return get_minkowski(v1, v2, 2)


# constant values for metric names
METRICS = {"euclidean": get_euclidean, "manhattan": get_manhattan}


# KNN classifier
class KNN:
    """Class to implement the K nearest neighbour classification.
    Takes two hyperparameters:
        K: number of neighbours to vote on the class
        metric: string of either "euclidean" or "manhattan"""

    def __init__(self, k=3, metric="euclidean"):
        if k < 1:
            raise ValueError("k must be at least 1")
        if metric not in METRICS:
            raise ValueError(f"metric must be one of {list(METRICS)}")

        self.k = k
        self.metric = metric
        self.X_train = []
        self.y_train = []

    def fit(self, training_data, class_labels):
        """Function to store training data in memory.
        Takes two parameters:
            training_data: training feature data as a list of feature vectors
            class_labels: labels for each class, one per vector feature.

        Returns self."""

        self.X_train = [list(row) for row in training_data]
        self.y_train = list(class_labels)

        if len(self.X_train) != len(self.y_train):
            raise ValueError("training data and class labels should have the same number of rows")
        return self

    def predict_one(self, query):
        """Function to return the most represented class across k nearest neighbours
           from every training instance.
           Takes one parameter:
               query: singular feature vector"""

        # get current metric being used
        get_distance = METRICS[self.metric]

        # create list of distances
        distances = []
        # each distance is a tuple in the format (distance, feature label)
        for features, label in zip(self.X_train, self.y_train):
            distances.append((get_distance(query, features), label))

        # sort distances in descending order with nearest neighbour first
        distances.sort(key=lambda pair: pair[0])
        # retrieve nearest value
        nearest = distances[:self.k]

        # use counter library to retrieve most voted nearest value
        votes = Counter(label for _, label in nearest)
        return votes.most_common(1)[0][0]

    def predict(self, feature_vectors):
        """Function to return a list of predicted class labels.
           Takes one parameter:
              feature_vectors: list of predicted class labels per feature vector"""
        return [self.predict_one(list(query)) for query in feature_vectors]

    def score(self, X, y):
        """Function to return accuracy score based off correct predictions / total predictions
           Takes two parameters:
               training_data: training feature data as a list of feature vectors
               class_labels: labels for each class, one per vector feature. """

        predictions = self.predict(X)
        correct = 0
        for p, t in zip(predictions, y):
            if p == t:
                correct += 1
        return correct / len(predictions)


# test harness file
def tester():
    # use lab testing examples
    v_a, v_b = [0, 0, 0], [255, 255, 255]
    print("Manhattan:", get_manhattan(v_a, v_b), " expected 765.0")
    print("Euclidean:", round(get_euclidean(v_a, v_b), 4), " expected 441.6729")
    print("Minkowski p=3:", round(get_minkowski(v_a, v_b, 3), 4), " expected 367.7736")


if __name__ == "__main__":
    tester()
