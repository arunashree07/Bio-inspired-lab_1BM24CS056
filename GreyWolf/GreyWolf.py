import numpy as np
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-10.0 * (x - 0.5)))


def fitness_function(mask, X_train, y_train, X_val, y_val, alpha=0.99):
    if np.sum(mask) == 0:
        return 1.0

    selected_idx = np.where(mask == 1)[0]
    clf = RandomForestClassifier(n_estimators=30, random_state=42, n_jobs=-1)
    clf.fit(X_train[:, selected_idx], y_train)
    preds = clf.predict(X_val[:, selected_idx])

    error_rate = 1.0 - accuracy_score(y_val, preds)
    feature_ratio = len(selected_idx) / len(mask)

    return alpha * error_rate + (1.0 - alpha) * feature_ratio


def binary_gwo(
    X_train, y_train, X_val, y_val, n_wolves=10, max_iter=20, alpha_weight=0.99
):
    n_features = X_train.shape[1]

    positions = np.random.randint(0, 2, size=(n_wolves, n_features))

    alpha_pos = np.zeros(n_features, dtype=int)
    alpha_score = float("inf")

    beta_pos = np.zeros(n_features, dtype=int)
    beta_score = float("inf")

    delta_pos = np.zeros(n_features, dtype=int)
    delta_score = float("inf")

    for t in range(max_iter):
        # 1. Evaluate fitness and update alpha, beta, delta
        for i in range(n_wolves):
            score = fitness_function(
                positions[i], X_train, y_train, X_val, y_val, alpha_weight
            )

            if score < alpha_score:
                delta_score, delta_pos = beta_score, beta_pos.copy()
                beta_score, beta_pos = alpha_score, alpha_pos.copy()
                alpha_score, alpha_pos = score, positions[i].copy()
            elif score < beta_score:
                delta_score, delta_pos = beta_score, beta_pos.copy()
                beta_score, beta_pos = score, positions[i].copy()
            elif score < delta_score:
                delta_score, delta_pos = score, positions[i].copy()

        a = 2.0 - t * (2.0 / max_iter)

        for i in range(n_wolves):
            r1, r2 = np.random.rand(n_features), np.random.rand(n_features)
            A1, C1 = 2 * a * r1 - a, 2 * r2
            D_alpha = np.abs(C1 * alpha_pos - positions[i])
            X1 = alpha_pos - A1 * D_alpha

            r1, r2 = np.random.rand(n_features), np.random.rand(n_features)
            A2, C2 = 2 * a * r1 - a, 2 * r2
            D_beta = np.abs(C2 * beta_pos - positions[i])
            X2 = beta_pos - A2 * D_beta

            r1, r2 = np.random.rand(n_features), np.random.rand(n_features)
            A3, C3 = 2 * a * r1 - a, 2 * r2
            D_delta = np.abs(C3 * delta_pos - positions[i])
            X3 = delta_pos - A3 * D_delta

            X_cont = (X1 + X2 + X3) / 3.0

            prob = sigmoid(X_cont)
            positions[i] = (np.random.rand(n_features) < prob).astype(int)

        print(
            f"Iter {t+1:02d}/{max_iter} | Best Fitness: {alpha_score:.4f} | Selected Features: {np.sum(alpha_pos)}/{n_features}"
        )

    return alpha_pos, alpha_score


if __name__ == "__main__":
    X, y = make_classification(
        n_samples=2000, n_features=41, n_informative=12, random_state=42
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.3, random_state=42
    )

    best_mask, best_fitness = binary_gwo(
        X_train, y_train, X_val, y_val, n_wolves=8, max_iter=10
    )
    print("\nSelected Feature Indices:", np.where(best_mask == 1)[0])
