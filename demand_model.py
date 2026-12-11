
import numpy as np


# ==========================================
# FEATURE TRANSFORMATION
# ==========================================

def transform_features(X):

    month = X["month"].to_numpy(dtype=int)

    weekday = X["day_of_week"].to_numpy(
        dtype=int
    )

    capacity = X["capacity"].to_numpy(
        dtype=float
    )

    lead = (
        X["lead_days"].to_numpy(dtype=float)
        / 90
    )

    otb = (
        X["otb_rooms"].to_numpy(dtype=float)
        / capacity
    )

    pickup = (
        X["pickup_7d"].to_numpy(dtype=float)
        / capacity
    )

    event = X["is_event"].to_numpy(
        dtype=float
    )

    weekend = X["is_weekend"].to_numpy(
        dtype=float
    )

    rate = (
        X["reference_rate"].to_numpy(dtype=float)
        / 100
    )

    month_encoded = np.eye(12)[month - 1]

    weekday_encoded = np.eye(7)[weekday]

    return np.column_stack([
        month_encoded,
        weekday_encoded,
        event,
        weekend,
        rate,
        capacity / 180,
        lead,
        lead ** 2,
        np.log1p(lead * 90),
        otb,
        otb ** 2,
        pickup,
        pickup ** 2,
        otb * lead,
        pickup * lead,
        event * lead,
        month_encoded * lead[:, None],
        month_encoded * otb[:, None]
    ])


# ==========================================
# RIDGE REGRESSION
# ==========================================

class DemandRegressor:

    def __init__(self, alpha=10.0):

        self.alpha = alpha

        self.mean_ = None
        self.scale_ = None
        self.coef_ = None

    def fit(self, X, y):

        X = transform_features(X)

        y = np.asarray(y, dtype=float)

        self.mean_ = X.mean(axis=0)

        self.scale_ = X.std(axis=0)

        self.scale_[
            self.scale_ < 1e-10
        ] = 1.0

        X = (
            X - self.mean_
        ) / self.scale_

        X = np.column_stack([
            np.ones(len(X)),
            X
        ])

        penalty = (
            self.alpha
            * np.eye(X.shape[1])
        )

        # Do not penalize the intercept.

        penalty[0, 0] = 0

        self.coef_ = np.linalg.solve(
            X.T @ X + penalty,
            X.T @ y
        )

        return self

    def predict(self, X):

        if self.coef_ is None:
            raise RuntimeError(
                "Model must be trained first."
            )

        X = transform_features(X)

        X = (
            X - self.mean_
        ) / self.scale_

        X = np.column_stack([
            np.ones(len(X)),
            X
        ])

        return X @ self.coef_


# ==========================================
# EVALUATION METRICS
# ==========================================

def mean_absolute_error(y_true, y_pred):

    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    return np.mean(
        np.abs(y_true - y_pred)
    )


def mean_squared_error(y_true, y_pred):

    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    return np.mean(
        (y_true - y_pred) ** 2
    )

