"""main.py (à la racine) : teste tout le pipeline avec les DP Builder et Strategy.
VirusModelBuilder -> VirusDiagnosisSystem -> entraînement -> évaluation -> diagnostic
"""
from core.builder import VirusModelBuilder
from pipeline.trainer import build_and_train
from utils.preprocessing import PatientData

CONFIGURATIONS = [
    ("logistic_regression", "gradient_descent"),
    ("logistic_regression", "adam"),
    ("neural_network", "gradient_descent"),
    ("neural_network", "adam"),
    ("knn", None),
]


def main():
    # 1. Builder + Strategy : même construction, modèles et optimiseurs interchangeables
    for model, optimizer in CONFIGURATIONS:
        scores = build_and_train(model=model, optimizer=optimizer).evaluate()
        nom = f"{model} + {optimizer or '-'}"
        print(f"{nom:35s}", {k: round(v, 3) for k, v in scores.items()})

    # 2. Le système construit par le Builder (exemple du cours)
    system = (
        VirusModelBuilder()
        .load_dataset("data/patient_data.csv")
        .with_default_preprocessing()
        .choose_model("logistic_regression")
        .configure_optimizer("adam")
        .build()
    )
    system.train()

    # 3. Diagnostic : probabilité >= 0.5 -> "Infecté", sinon "Sain"
    patients = {
        "Patient 1 (fièvre, toux, 39.2, PCR+)": PatientData(["fièvre", "toux"], 39.2, {"PCR": 1}),
        "Patient 2 (aucun symptôme, 36.8, PCR-)": PatientData([], 36.8, {"PCR": 0}),
    }
    for nom, patient in patients.items():
        print(f"{nom} -> probabilité = {system.probability(patient):.2f} -> {system.diagnose(patient)}")


if __name__ == "__main__":
    main()
