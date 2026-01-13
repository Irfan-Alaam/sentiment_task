from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV

def train_logistic_regression(X_train, y_train):
    model = LogisticRegression(
        max_iter=3000,
        class_weight="balanced",
        solver="saga",
        n_jobs=-1
    )

    param_grid = {
        "C": [0.01, 0.1, 0.5, 0.8, 1.0, 2.0],
        "penalty": ["l2"]
    }

    grid = GridSearchCV(
        model,
        param_grid,
        cv=5,
        scoring="accuracy",
        n_jobs=-1
    )

    grid.fit(X_train, y_train)

    print("Best params:", grid.best_params_)
    print("Best CV accuracy:", grid.best_score_)

    return grid.best_estimator_
