"""core/diagnosis_system.py : DP Builder - produit final construit par VirusModelBuilder."""
from pipeline.evaluator import Evaluator
from pipeline.predictor import ClinicalPredictor


class VirusDiagnosisSystem:
    """Système complet prêt à l'emploi : données préparées + modèle + normalisation."""

    def __init__(self, model, train_set, test_set, scaler):
        self._model = model
        self.train_set = train_set
        self.test_set = test_set
        self.scaler = scaler

    @property
    def model(self):
        return self._model

    def set_model(self, model):
        """DP Strategy : changer de modèle sans toucher au reste du système."""
        self._model = model

    def train(self):
        self._model.train(self.train_set.X, self.train_set.y)
        return self

    def evaluate(self):
        return Evaluator(self._model).evaluate(self.test_set)

    def diagnose(self, patient_data):
        return ClinicalPredictor(self._model, self.scaler).diagnose(patient_data)

    def probability(self, patient_data):
        return ClinicalPredictor(self._model, self.scaler).probability(patient_data)
