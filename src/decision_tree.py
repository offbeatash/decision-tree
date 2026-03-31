import numpy as np

class DecisionTree:
    def __init__(self, feature= None, threshold= None, left= None, right= None, value= None, max_depth= 5, n_features= None):
        self.feature = feature
        self.threshold = threshold
        self.left = left
        self.right = right
        self.value = value
        self.max_depth = max_depth  
        self.root = None
        self.n_features = n_features

    def gini(self, y):
        m = len(y)
        if m==0:
            return 0 
        
        p1 = np.sum(y) / m
        p0 = 1 - p1

        return 1 - (p0**2 + p1**2)
    
    def split(self, x, y, feature, threshold):
        left_idx = x[:, feature] < threshold
        right_idx = x[:, feature] >= threshold

        return x[left_idx], x[right_idx], y[left_idx], y[right_idx]
    
    def best_split(self, x, y):
        best_feature= None
        best_threshold= None
        best_gini= float('inf')

        n_features = x.shape[1]

        features = np.random.choice(
            n_features,
            self.n_features,
            replace=False
        ) if self.n_features else range(n_features)

        for feature in features:
            values = np.unique(x[:, feature])
            thresholds = (values[:-1] + values[1:]) / 2

            for t in thresholds:
                _, _, y_left, y_right = self.split(x, y, feature, t)

                if len(y_left) == 0 or len(y_right) == 0:
                    continue

                gini_left = self.gini(y_left)
                gini_right = self.gini(y_right)

                gini_total = (len(y_left) * gini_left + len(y_right) * gini_right) / len(y)

                if gini_total < best_gini:
                    best_gini = gini_total
                    best_feature = feature
                    best_threshold = t

        return best_feature, best_threshold


    def build_tree(self, x, y, depth = 0):
        if len(y) == 0:
            return None
        n_samples, n_feature = x.shape

        if len(set(y)) == 1:
            return DecisionTree(value=y[0])
        
        if depth >= self.max_depth:
            return DecisionTree(value=self.most_common_label(y))
        
        feature, threshold = self.best_split(x, y)

        if feature is None:
            return DecisionTree(value=self.most_common_label(y))
        
        x_left, x_right, y_left, y_right = self.split(x, y, feature, threshold)

        #recursive build
        left = self.build_tree(x_left, y_left, depth + 1)
        right = self.build_tree(x_right, y_right, depth + 1)

        return DecisionTree(feature, threshold,left,right)
    
    def most_common_label(self, y):
        return np.bincount(y).argmax()
    
    def fit(self, x, y):
        self.root = self.build_tree(x, y)

    def traverse(self, node, x):
        if node is None:
            return None
        if node.value is not None:
            return node.value
        if x[node.feature] < node.threshold:
            return self.traverse(node.left, x)
        else:
            return self.traverse(node.right, x)

    def predict(self, x):
        return np.array([self.traverse(self.root, xi) for xi in x])