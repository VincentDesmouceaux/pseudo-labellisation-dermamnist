#!/usr/bin/env python3
from pathlib import Path
import shutil
import py_compile

TARGET = Path('../build_readme.py').resolve( )

if not TARGET.exists():
    raise SystemExit(f'Fichier introuvable : {TARGET}')

backup = TARGET.with_suffix('.py.bak')
shutil.copy2(TARGET, backup)

text = TARGET.read_text(encoding='utf-8')
start_marker = 'def run_label_spreading_experiment('
end_marker = '\n\n# ============================================================\n# Figures'

if start_marker not in text or end_marker not in text:
    raise SystemExit(
        'Impossible de trouver la fonction à remplacer. '
        'Le fichier build_readme.py ne correspond pas à la version attendue.'
    )

start = text.index(start_marker)
end = text.index(end_marker, start)

replacement = r'''def run_label_spreading_experiment(
    *,
    train_embeddings: np.ndarray,
    test_embeddings: np.ndarray,
    semi_supervised_labels: np.ndarray,
    y_test: np.ndarray,
    k: int,
    gamma: float,
    alpha: float,
    experiment_name: str,
    max_iter: int = 100,
) -> dict[str, Any]:
    """Entraîne LabelSpreading et sécurise les probabilités du graphe.

    Avec un petit nombre de voisins, le graphe k-NN peut contenir des
    composantes sans aucun nœud labellisé. Scikit-learn normalise alors une
    ligne de somme nulle et produit des NaN. Les lignes invalides sont
    remplacées par la distribution a priori des classes réellement connues.
    """

    kernel = KNNRBFKernel(
        n_neighbors=k,
        gamma=gamma,
        n_jobs=-1,
    )

    model = LabelSpreading(
        kernel=kernel,
        alpha=alpha,
        max_iter=max_iter,
        tol=1e-3,
        n_jobs=-1,
    )

    known_mask = semi_supervised_labels != -1
    known_labels = semi_supervised_labels[known_mask].astype(int)

    class_counts = np.bincount(
        known_labels,
        minlength=int(np.max(known_labels)) + 1,
    ).astype(np.float64)

    class_priors = class_counts / class_counts.sum()

    start_time = time.perf_counter()

    with warnings.catch_warnings(record=True) as caught_warnings:
        warnings.simplefilter("always")
        model.fit(train_embeddings, semi_supervised_labels)

        train_distributions = np.asarray(
            model.label_distributions_,
            dtype=np.float64,
        )

        train_distributions = np.nan_to_num(
            train_distributions,
            nan=0.0,
            posinf=0.0,
            neginf=0.0,
        )

        train_sums = train_distributions.sum(axis=1, keepdims=True)
        invalid_train_rows = train_sums[:, 0] <= 0.0
        valid_train_rows = ~invalid_train_rows

        if np.any(valid_train_rows):
            train_distributions[valid_train_rows] /= train_sums[
                valid_train_rows
            ]

        if np.any(invalid_train_rows):
            train_distributions[invalid_train_rows] = class_priors

        model.label_distributions_ = train_distributions
        model.transduction_ = model.classes_[
            np.argmax(train_distributions, axis=1)
        ]

        probabilities = np.asarray(
            model.predict_proba(test_embeddings),
            dtype=np.float64,
        )

    elapsed = time.perf_counter() - start_time

    probabilities = np.nan_to_num(
        probabilities,
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )

    probability_sums = probabilities.sum(axis=1, keepdims=True)
    invalid_test_rows = probability_sums[:, 0] <= 0.0
    valid_test_rows = ~invalid_test_rows

    if np.any(valid_test_rows):
        probabilities[valid_test_rows] /= probability_sums[valid_test_rows]

    if np.any(invalid_test_rows):
        probabilities[invalid_test_rows] = class_priors

    predictions = model.classes_[np.argmax(probabilities, axis=1)]

    invalid_train_count = int(np.sum(invalid_train_rows))
    invalid_test_count = int(np.sum(invalid_test_rows))

    result = {
        "representation": experiment_name,
        "n_labeled": int(np.sum(known_mask)),
        "k": k,
        "gamma": gamma,
        "alpha": alpha,
        "auc": roc_auc_score(
            y_test,
            probabilities,
            multi_class="ovr",
            average="macro",
        ),
        "accuracy": accuracy_score(y_test, predictions),
        "f1_macro": f1_score(y_test, predictions, average="macro"),
        "n_iter": int(model.n_iter_),
        "converged": bool(model.n_iter_ < max_iter),
        "elapsed_seconds": elapsed,
        "warnings": len(caught_warnings),
        "repaired_train_rows": invalid_train_count,
        "repaired_test_rows": invalid_test_count,
    }

    repair_message = ""
    if invalid_train_count or invalid_test_count:
        repair_message = (
            f", lignes réparées train/test="
            f"{invalid_train_count}/{invalid_test_count}"
        )

    print(
        f"{experiment_name} | k={k}, gamma={gamma} | "
        f"AUC={result['auc']:.4f}, "
        f"accuracy={result['accuracy']:.4f}, "
        f"F1 macro={result['f1_macro']:.4f}, "
        f"itérations={result['n_iter']}"
        f"{repair_message}"
    )

    return {
        "result": result,
        "model": model,
        "predictions": predictions,
        "probabilities": probabilities,
    }
'''

patched = text[:start] + replacement + text[end:]
old_grid = '''    grid_table = grid_results[\n        [\n            "k",\n            "gamma",\n            "auc",\n            "accuracy",\n            "f1_macro",\n            "n_iter",\n            "converged",\n            "elapsed_seconds",\n        ]\n    ].sort_values(["k", "gamma"]).copy()\n    grid_table.columns = [\n        "k",\n        "Gamma",\n        "AUC",\n        "Accuracy",\n        "F1 macro",\n        "Itérations",\n        "Convergence",\n        "Secondes",\n    ]\n'''

new_grid = '''    grid_table = grid_results[\n        [\n            "k",\n            "gamma",\n            "auc",\n            "accuracy",\n            "f1_macro",\n            "n_iter",\n            "converged",\n            "repaired_train_rows",\n            "repaired_test_rows",\n            "elapsed_seconds",\n        ]\n    ].sort_values(["k", "gamma"]).copy()\n    grid_table.columns = [\n        "k",\n        "Gamma",\n        "AUC",\n        "Accuracy",\n        "F1 macro",\n        "Itérations",\n        "Convergence",\n        "Lignes train réparées",\n        "Lignes test réparées",\n        "Secondes",\n    ]\n'''

if old_grid in patched:
    patched = patched.replace(old_grid, new_grid)

TARGET.write_text(patched, encoding='utf-8')
py_compile.compile(str(TARGET), doraise=True)

print('Correctif appliqué avec succès.')
print(f'Sauvegarde : {backup}')
print(f'Fichier corrigé : {TARGET}')
