"""Tests des DP Builder et Strategy."""
import numpy as np
import pytest

from core.builder import VirusModelBuilder
from core.diagnosis_system import VirusDiagnosisSystem
from core.knn import KNN
from core.logistic_regression import LogisticRegression
from core.optimizer import Adam, GradientDescent
from pipeline.trainer import Trainer, build_and_train
from utils.preprocessing import PatientData

CSV = "data/patient_data.csv"


def test_builder_construit_un_systeme_complet():
    system = (
        VirusModelBuilder()
        .load_dataset(CSV)
        .with_default_preprocessing()
        .choose_model("logistic_regression")
        .configure_optimizer("adam")
        .build()
    )
    assert isinstance(system, VirusDiagnosisSystem)
    assert len(system.train_set) == 240 and len(system.test_set) == 60
    system.train()
    assert system.evaluate()["accuracy"] >= 0.9
    assert system.diagnose(PatientData(["fièvre", "toux"], 39.2, {"PCR": 1})) == "Infecté"
    assert system.diagnose(PatientData([], 36.8, {"PCR": 0})) == "Sain"


def test_builder_refuse_des_etapes_manquantes():
    with pytest.raises(ValueError):
        VirusModelBuilder().choose_model("knn").build()
    with pytest.raises(ValueError):
        VirusModelBuilder().with_default_preprocessing()


def test_builder_refuse_un_nom_inconnu():
    with pytest.raises(ValueError):
        VirusModelBuilder().choose_model("svm")
    with pytest.raises(ValueError):
        VirusModelBuilder().choose_model("logistic_regression").configure_optimizer("rmsprop")
    with pytest.raises(ValueError):
        VirusModelBuilder().choose_model("knn").configure_optimizer("adam")


@pytest.mark.parametrize("model, optimizer", [
    ("logistic_regression", "gradient_descent"),
    ("logistic_regression", "adam"),
    ("neural_network", "gradient_descent"),
    ("neural_network", "adam"),
    ("knn", None),
])
def test_strategies_interchangeables(model, optimizer):
    assert build_and_train(CSV, model, optimizer).evaluate()["accuracy"] >= 0.9


def test_changer_de_strategie_dans_le_systeme():
    system = VirusModelBuilder().load_dataset(CSV).with_default_preprocessing().choose_model("knn").build()
    system.set_model(LogisticRegression())
    system.train()
    assert isinstance(system.model, LogisticRegression)


def test_trainer_change_de_modele():
    X = np.array([[0.0], [0.1], [3.0], [3.1]])
    y = np.array([0, 0, 1, 1], dtype=float)

    class Donnees:
        pass
    d = Donnees()
    d.X, d.y = X, y
    trainer = Trainer(LogisticRegression())
    trainer.set_model(KNN(k=1))
    assert isinstance(trainer.train(d), KNN)


@pytest.mark.parametrize("optimizer", [GradientDescent(0.1), Adam(0.1)])
def test_optimiseurs_font_baisser_le_parametre(optimizer):
    p = np.array([1.0])
    for _ in range(20):
        optimizer.step([p], [2 * p])
    assert abs(p[0]) < 1.0
