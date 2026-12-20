"""core/builder.py : DP Builder - construit un VirusDiagnosisSystem étape par étape."""
from abc import ABC, abstractmethod

from core.dataset import Dataset
from core.diagnosis_system import VirusDiagnosisSystem
from core.knn import KNN
from core.logistic_regression import LogisticRegression
from core.neural_network import NeuralNetwork
from core.optimizer import Adam, GradientDescent

# DP Strategy : un nom -> une stratégie, sans aucun if/elif dans le pipeline
MODEL_STRATEGIES = {
    "logistic_regression": LogisticRegression,
    "neural_network": NeuralNetwork,
    "knn": KNN,
}

OPTIMIZER_STRATEGIES = {
    "gradient_descent": GradientDescent,
    "adam": Adam,
}


class ModelBuilder(ABC):
    """Interface Builder : les étapes de construction."""

    @abstractmethod
    def reset(self):
        pass

    @abstractmethod
    def load_dataset(self, path):
        pass

    @abstractmethod
    def with_default_preprocessing(self):
        pass

    @abstractmethod
    def choose_model(self, name, **params):
        pass

    @abstractmethod
    def configure_optimizer(self, name, **params):
        pass

    @abstractmethod
    def build(self):
        pass


class VirusModelBuilder(ModelBuilder):
    """Builder concret pour le diagnostic viral."""

    def __init__(self):
        self.reset()

    def reset(self):
        self._dataset = None
        self._train_set = self._test_set = self._scaler = None
        self._model = None
        return self

    def load_dataset(self, path):
        self._dataset = Dataset.from_csv(path)
        return self

    def with_default_preprocessing(self, test_ratio=0.2, seed=0):
        if self._dataset is None:
            raise ValueError("Charger les données avant le prétraitement")
        train_set, test_set = self._dataset.split(test_ratio, seed)
        self._train_set, self._scaler = train_set.standardize()
        self._test_set, _ = test_set.standardize(self._scaler)
        return self

    def choose_model(self, name, **params):
        if name not in MODEL_STRATEGIES:
            raise ValueError(f"Modèle inconnu : {name}")
        self._model = MODEL_STRATEGIES[name](**params)
        return self

    def configure_optimizer(self, name, **params):
        if name not in OPTIMIZER_STRATEGIES:
            raise ValueError(f"Optimiseur inconnu : {name}")
        if not hasattr(self._model, "set_optimizer"):
            raise ValueError("Ce modèle n'utilise pas d'optimiseur")
        self._model.set_optimizer(OPTIMIZER_STRATEGIES[name](**params))
        return self

    def build(self):
        if self._train_set is None or self._model is None:
            raise ValueError("Étapes manquantes : données, prétraitement et modèle sont obligatoires")
        system = VirusDiagnosisSystem(self._model, self._train_set, self._test_set, self._scaler)
        self.reset()
        return system
