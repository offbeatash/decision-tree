# Decision Tree & Random Forest from Scratch

This project implements **Decision Tree and Random Forest from scratch using NumPy**, without relying on machine learning libraries for model logic.

The goal is to understand how tree-based models work internally, including **splitting, impurity reduction, and ensemble learning**.

---

## Problem

Binary classification on the **Titanic dataset**:

```
Survived:
0 → Did not survive
1 → Survived
```

---

## Dataset

**Titanic (Kaggle)**

Features used:

* `Pclass` → passenger class
* `Age` → age (imputed)
* `Sex` → encoded (male=0, female=1)
* `Fare` → ticket price
* `FamilySize` → SibSp + Parch + 1
* `IsAlone` → whether passenger traveled alone

---

# Decision Tree

## Core Idea

Split data recursively to reduce impurity:

```
Is Age < 30?
 ├── Yes → further split
 └── No  → predict class
```

---

## Gini Impurity

```
Gini = 1 - (p₀² + p₁²)
```

* Measures how mixed a node is
* Goal: minimize impurity after each split

---

## Algorithm

1. Try all features and thresholds
2. Compute Gini impurity for each split
3. Choose split with lowest impurity
4. Recursively build left/right subtrees
5. Stop when:

   * node is pure
   * max depth reached
   * too few samples

---

## Implementation Highlights

* Custom `Node` class
* Recursive `build_tree()`
* `best_split()` using Gini
* Tree traversal for prediction

---

## Results

```
Accuracy ≈ 0.82
```

---

## Limitation

```
High variance → prone to overfitting
```

---

# Random Forest

## Core Idea

Combine multiple decision trees to improve stability:

```
Train many trees → combine predictions → majority vote
```

---

## Key Techniques

### 1. Bootstrap Sampling

```
Random sampling with replacement
```

Each tree sees different data.

---

### 2. Feature Randomness

```
Use random subset of features at each split
```

Ensures trees are different.

---

### 3. Aggregation (Voting)

```
Final prediction = majority vote of all trees
```

---

## Algorithm

1. For each tree:

   * sample data (bootstrap)
   * train decision tree
2. Collect predictions from all trees
3. Average and round → final class

---

## Implementation Highlights

* Reused custom `DecisionTree`
* Bootstrap sampling with NumPy
* Feature subset selection per split
* Majority voting via averaging

---

## Results

```
Accuracy ≈ 0.82 – 0.83
```

---

## Improvement over Decision Tree

```
Reduced variance  
More stable predictions  
Better generalization
```

---

# Project Structure

```
decision_tree/
│
├── src/
│   ├── decision_tree.py
│   └── random_forest.py
│
├── notebooks/
│   └── decision_tree.ipynb
│
├── data/
│   └── titanic/
│       └── train.csv
│
└── README.md
```

---

# Key Concepts Covered

* Decision Trees
* Gini Impurity
* Recursive Algorithms
* Overfitting vs Variance
* Ensemble Learning
* Bootstrap Sampling
* Feature Randomness

---

# Key Insights

* Trees learn **decision rules**, not equations
* Feature engineering has the biggest impact
* Random Forest improves stability, not drastically accuracy
* More complexity does not guarantee better performance

---

# Tech Stack

* Python
* NumPy
* Pandas
* Matplotlib

---

# Why this Project Matters

This project demonstrates:

* Strong understanding of tree-based algorithms
* Ability to implement recursive models
* Knowledge of ensemble techniques
* Practical ML workflow and debugging

---

## Author

Ashish Pise