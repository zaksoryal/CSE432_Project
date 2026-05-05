# MiniLearn - a mini sklearn built from scratch for the CSE 432/532 SER project
#
# subpackages:
#   minilearn.preprocessing   - StandardScaler, train_test_split
#   minilearn.metrics         - regression, classification, and clustering metrics
#   minilearn.regression      - LinearRegression (normal equations + gradient descent)
#   minilearn.classifiers     - LogisticRegression, KNN, GaussianNaiveBayes, SVM, DecisionTree, ANN
#   minilearn.clustering      - KMeans (k-means++ init, multiple restarts)
#   minilearn.decomposition   - PCA (eigendecomposition)
#
# quick imports:
#   from minilearn.preprocessing import StandardScaler, train_test_split
#   from minilearn.classifiers import LogisticRegression, KNN, ANN
#   from minilearn.clustering import KMeans
#   from minilearn.decomposition import PCA
#   from minilearn.metrics import accuracy_score, adjusted_rand_score, k_fold_cv

__version__ = "0.4.0"
