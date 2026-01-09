from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from tensorflow.keras.datasets import mnist
from my_knn import my_Knn
import numpy as np


# Function to normalise training and test sets
def normalize_train_test(X_train, X_test):
    min_vals = X_train.min(axis=0)
    max_vals = X_train.max(axis=0)
    X_train_norm = (X_train - min_vals) / (max_vals - min_vals)
    X_test_norm = (X_test - min_vals) / (max_vals - min_vals)
    return X_train_norm, X_test_norm

# Function to plot accuracy vs k
def plot_accuracy_vs_k(k_values, accuracies, title="kNN Accuracy vs k", color='blue'):
    """
    Plot accuracy vs k for any dataset.

    Parameters:
    - k_values: list of k values
    - accuracies: corresponding accuracy values
    - title: plot title
    - color: line/marker color
    """
    plt.figure(figsize=(8,5))
    plt.plot(k_values, accuracies, marker='o', color=color)
    plt.xlabel("k")
    plt.ylabel("Accuracy")
    plt.title(title)
    plt.grid(True)
    plt.show()

# Function to test my_Knn on the Wine dataset
def test_wine(k_values):
    wine = load_wine()
    X, y = wine.data, wine.target

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )

    X_train, X_test = normalize_train_test(X_train, X_test)

    print("---- WINE RESULTS ----")

    wine_accuracies = []

    for k in k_values:
        model = my_Knn(k)
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        acc = model.test(y_test, y_pred)
        # precision_knn = precision_score(y_test, y_pred, average='macro')
        # recall_knn = recall_score(y_test, y_pred, average='macro')
        # f1_knn = f1_score(y_test, y_pred, average='macro')
        
        # Print the results
        print(f"k={k}: accuracy={acc:.4f}")
        wine_accuracies.append(acc)
        # print("Precision:", precision_knn)
        # print("Recall:", recall_knn)
        # print("F1 Score:", f1_knn)
    print("----------------------\n")

    # Plot accuracy vs k
    plot_accuracy_vs_k(k_values, wine_accuracies, title="kNN Accuracy vs k (Wine)", color='green')


def test_mnist(k_values, n_train=10000, n_test=2000, repeats=5):
    (X_train_full, y_train_full), (X_test_full, y_test_full) = mnist.load_data()

    # Flatten 28x28 → 784
    X_train_full = X_train_full.reshape(-1, 784) / 255
    X_test_full  = X_test_full.reshape(-1, 784) / 255

    print("---- MNIST RESULTS ----")

    all_mean_accuracies = []
    
    for k in k_values:
        accuracies = []

        for r in range(repeats):
            # Random subsets
            train_idx = np.random.choice(len(X_train_full), n_train, replace=False)
            test_idx  = np.random.choice(len(X_test_full),  n_test,  replace=False)

            X_tr = X_train_full[train_idx]
            y_tr = y_train_full[train_idx]
            X_te = X_test_full[test_idx]
            y_te = y_test_full[test_idx]

            model = my_Knn(k)
            model.fit(X_tr, y_tr)
            y_pred = model.predict(X_te)
            acc = model.test(y_te, y_pred)
            accuracies.append(acc)

        # Compute centre + spread
        mean_acc = np.mean(accuracies)
        std_acc = np.std(accuracies)
        all_mean_accuracies.append(mean_acc)

        print(f"k={k}: mean accuracy={mean_acc:.4f}, std={std_acc:.4f}")

    print("------------------------\n")

    # Call the plotting function
    plot_accuracy_vs_k(k_values, all_mean_accuracies, title="kNN Accuracy vs k (MNIST)", color='blue')

# ---------------------------------------------------------
# MAIN
# ---------------------------------------------------------
if __name__ == "__main__":

    k_values = [1,2,3,4,5,10,15,20,30,40,50]

    # Test on wine data
    test_wine(k_values)

    # Test on MNIST subsets
    test_mnist(k_values, n_train=10000, n_test=2000, repeats=5)