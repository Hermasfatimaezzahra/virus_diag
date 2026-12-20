"""core/optimizer.py : DP Strategy - algorithmes d'optimisation interchangeables."""
from abc import ABC, abstractmethod

import numpy as np


class OptimizerStrategy(ABC):
    """Interface Strategy : chaque optimiseur met à jour les paramètres à sa façon."""

    def __init__(self, learning_rate=0.1):
        self.learning_rate = learning_rate

    @abstractmethod
    def step(self, params, grads):
        pass


class GradientDescent(OptimizerStrategy):
    def step(self, params, grads):
        """Met à jour chaque paramètre (tableaux numpy) en place."""
        for p, g in zip(params, grads):
            p -= self.learning_rate * g


class Adam(OptimizerStrategy):
    def __init__(self, learning_rate=0.05, beta1=0.9, beta2=0.999, eps=1e-8):
        super().__init__(learning_rate)
        self._beta1, self._beta2, self._eps = beta1, beta2, eps
        self._m = self._v = None
        self._t = 0

    def step(self, params, grads):
        if self._m is None:
            self._m = [np.zeros_like(p) for p in params]
            self._v = [np.zeros_like(p) for p in params]
        self._t += 1
        for i, (p, g) in enumerate(zip(params, grads)):
            self._m[i] = self._beta1 * self._m[i] + (1 - self._beta1) * g
            self._v[i] = self._beta2 * self._v[i] + (1 - self._beta2) * g ** 2
            m_hat = self._m[i] / (1 - self._beta1 ** self._t)
            v_hat = self._v[i] / (1 - self._beta2 ** self._t)
            p -= self.learning_rate * m_hat / (np.sqrt(v_hat) + self._eps)
