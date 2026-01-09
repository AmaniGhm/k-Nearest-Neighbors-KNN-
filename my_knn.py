import matplotlib.pyplot as plt
from scipy.stats import mode
import numpy as np

class my_Knn:

    def __init__(self, k):
        self.k = k
        self.trained = False

    def fit(self, X_train, y_train):
        """
        Store training data.
        """
        self.X_train = X_train
        self.y_train = y_train
        self.trained = True

    def predict(self, X_test):
        """
        Compute predictions for X_test.
        """
        if not self.trained:
            raise Exception("Model not trained. Call fit() first.")

        y_pred = []

        # For each test example
        for x in X_test:
            # Compute Euclidean distances to all training points
            distances = np.sqrt(np.sum((self.X_train - x)**2, axis=1))

            # Sort distances and pick k nearest neighbors
            nn_indices = np.argsort(distances)[:self.k]

            # Their labels
            nn_labels = self.y_train[nn_indices]

            # Majority vote using scipy.stats.mode
            prediction = mode(nn_labels, keepdims=False).mode

            y_pred.append(prediction)

        return np.array(y_pred)

    def test(self, y_test, y_pred):
        """
        Compute accuracy of predictions.
        """
        correct = np.sum(y_test == y_pred)
        total = len(y_test)
        accuracy = correct / total
        return accuracy


# from tensorflow.keras.datasets import mnist
# (X_train, y_train), (X_test, y_test) = mnist.load_data()

# nr = 6
# nc = 6
# N = X_train.shape[0]
# fig1, ax = plt.subplots(nrows=nr, ncols=nc,layout="tight", figsize=(7,8))
# fig1.tight_layout()
# for i in range(nr):
#   for j in range(nc):
#     ax[i,j].set_yticks([])
#     ax[i,j].set_xticks([])
#     l = np.random.randint(N)
#     ax[i,j].imshow(np.reshape(X_train[l,:],(28,28)),cmap='Greys')
# plt.show() # this will display a random sample of 36 images from the MNIST training set