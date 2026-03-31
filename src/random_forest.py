import numpy as np
from src.decision_tree import DecisionTree

class RandomForest:
    def __init__(self,n_trees = 100, max_depth = 5):
        self.n_trees = n_trees
        self.max_depth = max_depth
        self.trees = []

    def bootstrapping(self,x,y):
        n_samples = x.shape[0]
        indices = np.random.choice(n_samples, n_samples, replace=True)
        return x[indices], y[indices]

    def fit(self, x, y):
        self.trees = []

        for _ in range(self.n_trees):
            n_features = int(np.sqrt(x.shape[1]))
            tree = DecisionTree(max_depth=self.max_depth, n_features = n_features)

            x_sample, y_sample = self.bootstrapping(x, y)

            tree.fit(x_sample, y_sample)    
            self.trees.append(tree)

    def predict(self, x):
        trees_preds = np.array([tree.predict(x) for tree in self.trees])

        return np.round(np.mean(trees_preds, axis=0)).astype(int)