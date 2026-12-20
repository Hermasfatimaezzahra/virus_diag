"""pipeline/trainer.py : entraîne le modèle (boucle d'apprentissage).

DP Strategy : Trainer est le contexte, le modèle est la stratégie interchangeable.
DP Builder : build_and_train() construit le système avec VirusModelBuilder.
"""
from core.builder import VirusModelBuilder


class Trainer:
    def __init__(self, model):
        self._model = model

    def set_model(self, model):
        self._model = model

    def train(self, dataset):
        self._model.train(dataset.X, dataset.y)
        return self._model


def build_and_train(path="data/patient_data.csv", model="logistic_regression", optimizer="gradient_descent"):
    builder = (
        VirusModelBuilder()
        .load_dataset(path)
        .with_default_preprocessing()
        .choose_model(model)
    )
    if optimizer is not None:
        builder.configure_optimizer(optimizer)
    return builder.build().train()
