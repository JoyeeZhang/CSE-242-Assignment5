import numpy as np


class DiagonalGMM:
    def __init__(self, n_components, seed, variance_floor=0.01, tol=1e-5, max_iter=300):
        self.n_components = n_components
        self.seed = seed
        self.variance_floor = variance_floor
        self.tol = tol
        self.max_iter = max_iter

    def _expectation(self, x):
        centered = x[:, None, :] - self.means_
        log_density = -0.5 * np.sum(
            np.log(2 * np.pi * self.variances_)
            + centered**2 / self.variances_, axis=2
        )
        log_joint = log_density + np.log(self.weights_)
        # Subtract the row maximum before exponentiating (log-sum-exp).
        row_max = log_joint.max(axis=1, keepdims=True)
        shifted = np.exp(log_joint - row_max)
        row_sum = shifted.sum(axis=1, keepdims=True)
        return shifted / row_sum, (row_max + np.log(row_sum)).ravel()

    def _maximization(self, x, responsibilities):
        mass = responsibilities.sum(axis=0)
        if np.any(mass <= 1e-10):
            raise FloatingPointError("A mixture component lost its effective membership.")
        self.weights_ = mass / mass.sum()
        self.means_ = (responsibilities.T @ x) / mass[:, None]
        centered = x[:, None, :] - self.means_
        variances = np.sum(responsibilities[:, :, None] * centered**2, axis=0)
        self.variances_ = np.maximum(variances / mass[:, None], self.variance_floor)

    def fit(self, x):
        if not 1 <= self.n_components <= len(x):
            raise ValueError("The component count must be between 1 and the sample size.")
        rng = np.random.default_rng(self.seed)
        starts = rng.choice(len(x), self.n_components, replace=False)
        self.weights_ = np.full(self.n_components, 1 / self.n_components)
        self.means_ = x[starts].copy()
        initial_variance = np.maximum(x.var(axis=0), self.variance_floor)
        self.variances_ = np.tile(initial_variance, (self.n_components, 1))

        responsibilities, log_density = self._expectation(x)
        self.history_ = [log_density.mean()]
        self.converged_ = False
        for _ in range(self.max_iter):
            self._maximization(x, responsibilities)
            responsibilities, log_density = self._expectation(x)
            current = log_density.mean()
            improvement = current - self.history_[-1]
            if not np.isfinite(current) or improvement < -1e-8:
                raise FloatingPointError("EM encountered an invalid likelihood update.")
            self.history_.append(current)
            if improvement <= self.tol:
                self.converged_ = True
                break
        return self

    def score_samples(self, x):
        """Return log density for each recording."""
        return self._expectation(x)[1]

    def predict_proba(self, x):
        """Return posterior component membership probabilities."""
        return self._expectation(x)[0]


def membership_entropy(probabilities):
    """Return membership entropy in nats, with the convention 0 log 0 = 0."""
    log_probabilities = np.zeros_like(probabilities)
    np.log(probabilities, out=log_probabilities, where=probabilities > 0)
    return -np.sum(probabilities * log_probabilities, axis=1)
