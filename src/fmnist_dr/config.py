"""Constants shared by the Iteration 3 experiments."""

SEED = 42

CLASS_NAMES = [
    "T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot",
]

N_PIXELS = 784
K_GRID = [10, 25, 50, 100, 150]
TRAIN_PER_CLASS = 1_000   # 10,000-image tuning subset
EMBED_PER_CLASS = 500     # 5,000-image subset for 2D projections
CV_FOLDS = 5
EMBED_NEIGHBORS = 50
TRADEOFF_TOL = 0.01       # 1 percentage point

# Test accuracy of the best scikit-learn configuration per classifier family,
# from the Fashion-MNIST benchmark (Xiao, Rasul & Vollgraf, 2017), full 60k training set.
LITERATURE_ACCURACY = {"gnb": 0.511, "dt": 0.798, "rf": 0.873, "svc": 0.897}

CLASSIFIER_LABELS = {
    "gnb": "Gaussian NB",
    "dt": "Decision Tree",
    "rf": "Random Forest",
    "svc": "SVC (RBF)",
}
