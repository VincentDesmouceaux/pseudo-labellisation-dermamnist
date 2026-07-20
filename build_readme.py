#!/usr/bin/env python3
"""
Exécute l'ensemble des expériences semi-supervisées DermaMNIST puis
met à jour automatiquement le README.md.

Le script est autonome : il ne dépend d'aucune variable créée dans un notebook.

Lancement :
    python build_readme.py

Options :
    python build_readme.py --force-embeddings
    python build_readme.py --project-root /chemin/du/projet
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import random
import sys
import time
import warnings
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import medmnist
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from medmnist import INFO
from scipy import sparse
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    f1_score,
    roc_auc_score,
)
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import normalize
from sklearn.semi_supervised import LabelSpreading
from torch.utils.data import DataLoader, Subset
from torchvision import transforms
from torchvision.models import ResNet18_Weights, resnet18


# ============================================================
# Configuration
# ============================================================

SEED = 42
DATA_FLAG = "dermamnist"
N_LABELED_PER_CLASS = 50

PSEUDO_THRESHOLDS = (0.80, 0.90, 0.95)
PSEUDO_MAX_ITERATIONS = 3
PSEUDO_INITIAL_EPOCHS = 5
PSEUDO_ITERATION_EPOCHS = 3
PSEUDO_MIN_MARGIN = 0.20
PSEUDO_MAX_PER_CLASS = 100
PSEUDO_MAX_FRACTION = 0.10

LABEL_SPREADING_ALPHA = 0.20
BASE_K = 10
BASE_GAMMA = 1.0
GRID_K_VALUES = (5, 10, 15)
GRID_GAMMA_VALUES = (0.5, 1.0, 2.0)

CNN_BASELINE_EPOCHS = 10
CNN_BATCH_SIZE = 32
EMBEDDING_BATCH_SIZE = 64

HYBRID_THRESHOLD = 0.95
HYBRID_TARGET_TOTAL = 1000
HYBRID_MAX_PER_CLASS = 100

AUTO_START = "<!-- AUTO_RESULTS_START -->"
AUTO_END = "<!-- AUTO_RESULTS_END -->"


@dataclass(frozen=True)
class ProjectPaths:
    root: Path
    readme: Path
    results: Path
    figures: Path
    embeddings: Path
    models: Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Exécute les expériences DermaMNIST et met à jour automatiquement README.md."
        )
    )
    parser.add_argument(
        "--project-root",
        type=Path,
        default=Path.cwd(),
        help="Racine du projet. Par défaut : dossier courant.",
    )
    parser.add_argument(
        "--force-embeddings",
        action="store_true",
        help="Recalcule les embeddings même si les fichiers .npy existent.",
    )
    return parser.parse_args()


def make_paths(root: Path) -> ProjectPaths:
    root = root.expanduser().resolve()
    paths = ProjectPaths(
        root=root,
        readme=root / "README.md",
        results=root / "results",
        figures=root / "figures",
        embeddings=root / "artifacts" / "embeddings",
        models=root / "models",
    )
    for directory in (
        paths.results,
        paths.figures,
        paths.embeddings,
        paths.models,
    ):
        directory.mkdir(parents=True, exist_ok=True)
    return paths


def set_reproducibility(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")

    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")

    return torch.device("cpu")


def print_section(title: str) -> None:
    print("\n" + "=" * 78)
    print(title)
    print("=" * 78)


def format_float(value: Any, digits: int = 4) -> str:
    if value is None:
        return ""

    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return str(value)

    if math.isnan(numeric):
        return ""

    return f"{numeric:.{digits}f}"


def markdown_table(
    dataframe: pd.DataFrame,
    float_digits: int = 4,
) -> str:
    """Convertit un DataFrame en tableau Markdown sans dépendre de tabulate."""

    if dataframe.empty:
        return "_Aucune donnée disponible._"

    df = dataframe.copy()

    for column in df.columns:
        df[column] = df[column].map(
            lambda value: (
                format_float(value, float_digits)
                if isinstance(value, (float, np.floating))
                else str(value)
            )
        )

    headers = [str(column) for column in df.columns]
    rows = df.astype(str).values.tolist()

    def escape(value: str) -> str:
        return value.replace("|", r"\|").replace("\n", " ")

    lines = [
        "| " + " | ".join(escape(header) for header in headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]

    for row in rows:
        lines.append(
            "| " + " | ".join(escape(value) for value in row) + " |"
        )

    return "\n".join(lines)


# ============================================================
# Données
# ============================================================


def load_dataset_configuration() -> tuple[type, dict[str, Any], int, int]:
    info = INFO[DATA_FLAG]
    data_class = getattr(medmnist, info["python_class"])
    n_channels = int(info["n_channels"])
    n_classes = len(info["label"])
    return data_class, info, n_channels, n_classes


def make_cnn_transforms() -> tuple[transforms.Compose, transforms.Compose]:
    train_transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(15),
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
            transforms.Normalize(
                mean=[0.5, 0.5, 0.5],
                std=[0.5, 0.5, 0.5],
            ),
        ]
    )

    test_transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.5, 0.5, 0.5],
                std=[0.5, 0.5, 0.5],
            ),
        ]
    )

    return train_transform, test_transform


def create_labeled_indices(
    true_labels: np.ndarray,
    n_classes: int,
    seed: int = SEED,
) -> tuple[list[int], list[int]]:
    rng = np.random.RandomState(seed)
    labeled_indices: list[int] = []

    for class_id in range(n_classes):
        class_indices = np.where(true_labels == class_id)[0]
        selected = rng.choice(
            class_indices,
            size=min(N_LABELED_PER_CLASS, len(class_indices)),
            replace=False,
        )
        labeled_indices.extend(selected.tolist())

    all_indices = np.arange(len(true_labels))
    unlabeled_indices = np.setdiff1d(
        all_indices,
        np.asarray(labeled_indices),
    ).tolist()

    return labeled_indices, unlabeled_indices


# ============================================================
# CNN simple et pseudo-labellisation
# ============================================================


class SimpleCNN(nn.Module):
    def __init__(self, in_channels: int, num_classes: int) -> None:
        super().__init__()

        self.layer1 = nn.Sequential(
            nn.Conv2d(in_channels, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )

        self.layer2 = nn.Sequential(
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )

        self.fc = nn.Linear(7 * 7 * 32, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.layer1(x)
        x = self.layer2(x)
        x = x.reshape(x.size(0), -1)
        return self.fc(x)


class SimpleCNNEmbeddingExtractor(nn.Module):
    def __init__(self, cnn_model: SimpleCNN) -> None:
        super().__init__()
        self.layer1 = cnn_model.layer1
        self.layer2 = cnn_model.layer2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.layer1(x)
        x = self.layer2(x)
        return x.reshape(x.size(0), -1)


def train_classifier(
    model: nn.Module,
    train_loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: nn.Module,
    epochs: int,
    prefix: str = "",
) -> None:
    model_device = next(model.parameters()).device

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        total_samples = 0

        for images, labels in train_loader:
            images = images.to(model_device)
            labels = labels.view(-1).long().to(model_device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * images.size(0)
            total_samples += images.size(0)

        average_loss = total_loss / max(total_samples, 1)
        print(
            f"{prefix} époque {epoch + 1}/{epochs} "
            f"- loss moyenne : {average_loss:.4f}"
        )


def evaluate_classifier(
    model: nn.Module,
    dataset: Any,
    batch_size: int = 128,
) -> dict[str, Any]:
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )

    model_device = next(model.parameters()).device
    model.eval()

    true_labels: list[int] = []
    all_probabilities: list[np.ndarray] = []
    predictions: list[int] = []

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(model_device)
            outputs = model(images)
            probabilities = torch.softmax(outputs, dim=1)
            batch_predictions = torch.argmax(probabilities, dim=1)

            true_labels.extend(labels.view(-1).cpu().numpy().tolist())
            all_probabilities.extend(probabilities.cpu().numpy())
            predictions.extend(batch_predictions.cpu().numpy().tolist())

    y_true = np.asarray(true_labels, dtype=int)
    y_proba = np.asarray(all_probabilities)
    y_pred = np.asarray(predictions, dtype=int)

    return {
        "auc": roc_auc_score(
            y_true,
            y_proba,
            multi_class="ovr",
            average="macro",
        ),
        "accuracy": accuracy_score(y_true, y_pred),
        "f1_macro": f1_score(y_true, y_pred, average="macro"),
        "predictions": y_pred,
        "probabilities": y_proba,
        "true_labels": y_true,
    }


def select_pseudo_labels(
    model: nn.Module,
    prediction_dataset: Any,
    candidate_indices: Iterable[int],
    threshold: float,
    min_margin: float,
    max_per_class: int,
    max_fraction: float,
    batch_size: int = 128,
) -> tuple[list[int], list[int], list[float]]:
    candidate_indices = sorted(list(candidate_indices))

    if not candidate_indices:
        return [], [], []

    prediction_subset = Subset(prediction_dataset, candidate_indices)
    prediction_loader = DataLoader(
        prediction_subset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )

    model_device = next(model.parameters()).device
    model.eval()

    candidates: list[dict[str, Any]] = []
    offset = 0

    with torch.no_grad():
        for images, _ in prediction_loader:
            images = images.to(model_device)
            outputs = model(images)
            probabilities = torch.softmax(outputs, dim=1)

            top2_probabilities, top2_classes = torch.topk(
                probabilities,
                k=2,
                dim=1,
            )

            top1_probability = top2_probabilities[:, 0]
            top2_probability = top2_probabilities[:, 1]
            predicted_class = top2_classes[:, 0]
            margin = top1_probability - top2_probability

            valid_mask = (
                (top1_probability >= threshold)
                & (margin >= min_margin)
            )

            current_batch_size = images.size(0)
            batch_indices = candidate_indices[
                offset : offset + current_batch_size
            ]

            for position in range(current_batch_size):
                if bool(valid_mask[position].item()):
                    candidates.append(
                        {
                            "index": batch_indices[position],
                            "label": int(predicted_class[position].item()),
                            "confidence": float(
                                top1_probability[position].item()
                            ),
                        }
                    )

            offset += current_batch_size

    candidates_by_class: defaultdict[int, list[dict[str, Any]]] = defaultdict(list)

    for candidate in candidates:
        candidates_by_class[candidate["label"]].append(candidate)

    selected_candidates: list[dict[str, Any]] = []

    for class_candidates in candidates_by_class.values():
        class_candidates = sorted(
            class_candidates,
            key=lambda item: item["confidence"],
            reverse=True,
        )
        selected_candidates.extend(class_candidates[:max_per_class])

    selected_candidates = sorted(
        selected_candidates,
        key=lambda item: item["confidence"],
        reverse=True,
    )

    max_total = max(1, int(len(candidate_indices) * max_fraction))
    selected_candidates = selected_candidates[:max_total]

    return (
        [item["index"] for item in selected_candidates],
        [item["label"] for item in selected_candidates],
        [item["confidence"] for item in selected_candidates],
    )


def run_pseudo_experiment(
    *,
    data_class: type,
    train_transform: Any,
    test_transform: Any,
    n_channels: int,
    n_classes: int,
    labeled_indices: list[int],
    unlabeled_indices: list[int],
    threshold: float,
    device: torch.device,
    max_iterations: int = PSEUDO_MAX_ITERATIONS,
) -> tuple[pd.DataFrame, dict[int, dict[str, torch.Tensor]], nn.Module]:
    set_reproducibility(SEED)

    train_dataset = data_class(
        split="train",
        transform=train_transform,
        download=True,
    )

    prediction_dataset = data_class(
        split="train",
        transform=test_transform,
        download=True,
    )

    test_dataset = data_class(
        split="test",
        transform=test_transform,
        download=True,
    )

    model = SimpleCNN(
        in_channels=n_channels,
        num_classes=n_classes,
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()

    current_labeled_indices = list(labeled_indices)
    remaining_unlabeled_indices = set(unlabeled_indices)

    history: list[dict[str, Any]] = []
    state_by_iteration: dict[int, dict[str, torch.Tensor]] = {}

    baseline_dataset = Subset(train_dataset, current_labeled_indices)
    baseline_loader = DataLoader(
        baseline_dataset,
        batch_size=CNN_BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        generator=torch.Generator().manual_seed(SEED),
    )

    train_classifier(
        model,
        baseline_loader,
        optimizer,
        criterion,
        epochs=PSEUDO_INITIAL_EPOCHS,
        prefix=f"Seuil {threshold:.2f} baseline",
    )

    baseline_metrics = evaluate_classifier(model, test_dataset)

    history.append(
        {
            "threshold": threshold,
            "iteration": 0,
            "train_size": len(current_labeled_indices),
            "pseudo_labels_added": 0,
            "remaining_unlabeled": len(remaining_unlabeled_indices),
            "mean_confidence": np.nan,
            "auc": baseline_metrics["auc"],
            "accuracy": baseline_metrics["accuracy"],
            "f1_macro": baseline_metrics["f1_macro"],
        }
    )
    state_by_iteration[0] = copy.deepcopy(model.state_dict())

    for iteration in range(1, max_iterations + 1):
        pseudo_indices, pseudo_labels, pseudo_confidences = select_pseudo_labels(
            model=model,
            prediction_dataset=prediction_dataset,
            candidate_indices=remaining_unlabeled_indices,
            threshold=threshold,
            min_margin=PSEUDO_MIN_MARGIN,
            max_per_class=PSEUDO_MAX_PER_CLASS,
            max_fraction=PSEUDO_MAX_FRACTION,
            batch_size=128,
        )

        if not pseudo_indices:
            print(
                f"Seuil {threshold:.2f}, itération {iteration}: "
                "aucun pseudo-label retenu."
            )
            break

        for index, pseudo_label in zip(pseudo_indices, pseudo_labels):
            train_dataset.labels[index] = pseudo_label

        current_labeled_indices.extend(pseudo_indices)
        remaining_unlabeled_indices.difference_update(pseudo_indices)

        iteration_dataset = Subset(train_dataset, current_labeled_indices)
        iteration_loader = DataLoader(
            iteration_dataset,
            batch_size=CNN_BATCH_SIZE,
            shuffle=True,
            num_workers=0,
            generator=torch.Generator().manual_seed(SEED + iteration),
        )

        train_classifier(
            model,
            iteration_loader,
            optimizer,
            criterion,
            epochs=PSEUDO_ITERATION_EPOCHS,
            prefix=f"Seuil {threshold:.2f}, itération {iteration}",
        )

        metrics = evaluate_classifier(model, test_dataset)

        history.append(
            {
                "threshold": threshold,
                "iteration": iteration,
                "train_size": len(current_labeled_indices),
                "pseudo_labels_added": len(pseudo_indices),
                "remaining_unlabeled": len(remaining_unlabeled_indices),
                "mean_confidence": float(np.mean(pseudo_confidences)),
                "auc": metrics["auc"],
                "accuracy": metrics["accuracy"],
                "f1_macro": metrics["f1_macro"],
            }
        )

        state_by_iteration[iteration] = copy.deepcopy(model.state_dict())

    return pd.DataFrame(history), state_by_iteration, model


# ============================================================
# Embeddings
# ============================================================


def extract_embeddings(
    model: nn.Module,
    data_loader: DataLoader,
    device: torch.device,
    label: str,
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    embeddings_batches: list[np.ndarray] = []
    labels_batches: list[np.ndarray] = []

    with torch.no_grad():
        for batch_number, (images, labels) in enumerate(data_loader, start=1):
            images = images.to(device)
            embeddings = model(images).view(images.size(0), -1)

            embeddings_batches.append(embeddings.cpu().numpy())
            labels_batches.append(labels.view(-1).cpu().numpy())

            if batch_number % 20 == 0:
                print(f"{label}: {batch_number} lots traités")

    return (
        np.concatenate(embeddings_batches, axis=0),
        np.concatenate(labels_batches, axis=0).astype(int),
    )


def load_or_compute_embeddings(
    *,
    model: nn.Module,
    train_loader: DataLoader,
    test_loader: DataLoader,
    device: torch.device,
    train_path: Path,
    test_path: Path,
    train_labels_path: Path,
    test_labels_path: Path,
    label: str,
    force: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    required_paths = (
        train_path,
        test_path,
        train_labels_path,
        test_labels_path,
    )

    if not force and all(path.exists() for path in required_paths):
        print(f"Chargement des embeddings {label} depuis le cache.")
        return (
            np.load(train_path),
            np.load(test_path),
            np.load(train_labels_path),
            np.load(test_labels_path),
        )

    print(f"Calcul des embeddings {label} du train.")
    train_embeddings, train_labels = extract_embeddings(
        model,
        train_loader,
        device,
        f"{label} train",
    )

    print(f"Calcul des embeddings {label} du test.")
    test_embeddings, test_labels = extract_embeddings(
        model,
        test_loader,
        device,
        f"{label} test",
    )

    np.save(train_path, train_embeddings)
    np.save(test_path, test_embeddings)
    np.save(train_labels_path, train_labels)
    np.save(test_labels_path, test_labels)

    return (
        train_embeddings,
        test_embeddings,
        train_labels,
        test_labels,
    )


# ============================================================
# LabelSpreading sur graphe k-NN pondéré RBF
# ============================================================


class KNNRBFKernel:
    def __init__(
        self,
        n_neighbors: int = 10,
        gamma: float = 1.0,
        n_jobs: int = -1,
    ) -> None:
        self.n_neighbors = int(n_neighbors)
        self.gamma = float(gamma)
        self.n_jobs = int(n_jobs)

    def __call__(
        self,
        x_reference: np.ndarray,
        x_query: np.ndarray | None = None,
    ) -> sparse.csr_matrix:
        same_dataset = x_query is None

        if same_dataset:
            x_query = x_reference

        assert x_query is not None

        requested_neighbors = self.n_neighbors + 1 if same_dataset else self.n_neighbors
        requested_neighbors = min(requested_neighbors, len(x_reference))

        nearest_neighbors = NearestNeighbors(
            n_neighbors=requested_neighbors,
            metric="euclidean",
            n_jobs=self.n_jobs,
        )
        nearest_neighbors.fit(x_reference)

        distances, indices = nearest_neighbors.kneighbors(
            x_query,
            return_distance=True,
        )

        if same_dataset:
            distances = distances[:, 1:]
            indices = indices[:, 1:]

        weights = np.exp(-self.gamma * np.square(distances))
        number_of_queries = len(x_query)

        rows = indices.ravel()
        columns = np.repeat(
            np.arange(number_of_queries),
            indices.shape[1],
        )

        affinity_matrix = sparse.csr_matrix(
            (weights.ravel(), (rows, columns)),
            shape=(len(x_reference), number_of_queries),
            dtype=np.float64,
        )

        if same_dataset:
            affinity_matrix = affinity_matrix.maximum(affinity_matrix.T)

        return affinity_matrix


def run_label_spreading_experiment(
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


# ============================================================
# Figures
# ============================================================


def save_threshold_figures(
    results: pd.DataFrame,
    figures_dir: Path,
) -> None:
    for metric, ylabel in (
        ("auc", "AUC"),
        ("accuracy", "Accuracy"),
        ("f1_macro", "F1 macro"),
        ("pseudo_labels_added", "Pseudo-labels ajoutés"),
    ):
        plt.figure(figsize=(9, 5))

        for threshold in sorted(results["threshold"].unique()):
            subset = results[
                results["threshold"] == threshold
            ].sort_values("iteration")

            plt.plot(
                subset["iteration"],
                subset[metric],
                marker="o",
                label=f"Seuil {threshold:.2f}",
            )

        plt.xlabel("Itération")
        plt.ylabel(ylabel)
        plt.title(f"Pseudo-labellisation — {ylabel}")
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(
            figures_dir / f"pseudo_{metric}.png",
            dpi=150,
        )
        plt.close()


def save_grid_figures(
    grid_results: pd.DataFrame,
    figures_dir: Path,
) -> None:
    for metric, ylabel in (
        ("f1_macro", "F1 macro"),
        ("accuracy", "Accuracy"),
        ("auc", "AUC"),
        ("n_iter", "Itérations avant arrêt"),
    ):
        plt.figure(figsize=(9, 5))

        for gamma in sorted(grid_results["gamma"].unique()):
            subset = grid_results[
                grid_results["gamma"] == gamma
            ].sort_values("k")

            plt.plot(
                subset["k"],
                subset[metric],
                marker="o",
                label=f"gamma={gamma}",
            )

        plt.xlabel("Nombre de voisins k")
        plt.ylabel(ylabel)
        plt.title(f"LabelSpreading ResNet18 — {ylabel}")
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(
            figures_dir / f"resnet_grid_{metric}.png",
            dpi=150,
        )
        plt.close()


def save_distribution_figure(
    distribution: pd.DataFrame,
    output_path: Path,
    title: str,
) -> None:
    plt.figure(figsize=(10, 5))
    plt.bar(
        distribution["class_id"].astype(str),
        distribution["count"],
    )
    plt.xlabel("Classe")
    plt.ylabel("Nombre de labels propagés")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def save_confusion_figure(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    n_classes: int,
    output_path: Path,
    title: str,
) -> None:
    matrix = confusion_matrix(
        y_true,
        y_pred,
        labels=list(range(n_classes)),
    )
    display = ConfusionMatrixDisplay(
        confusion_matrix=matrix,
        display_labels=list(range(n_classes)),
    )
    display.plot(
        xticks_rotation=45,
        values_format="d",
    )
    plt.title(title)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


# ============================================================
# Hybride
# ============================================================


def predict_confident_labels(
    model: nn.Module,
    dataset: Any,
    device: torch.device,
    batch_size: int = 128,
) -> tuple[np.ndarray, np.ndarray]:
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )

    model.eval()
    confidences: list[np.ndarray] = []
    predictions: list[np.ndarray] = []

    with torch.no_grad():
        for images, _ in loader:
            images = images.to(device)
            probabilities = torch.softmax(model(images), dim=1)
            batch_confidences, batch_predictions = torch.max(
                probabilities,
                dim=1,
            )
            confidences.append(batch_confidences.cpu().numpy())
            predictions.append(batch_predictions.cpu().numpy())

    return (
        np.concatenate(confidences),
        np.concatenate(predictions).astype(int),
    )


def create_hybrid_labels(
    *,
    true_labels: np.ndarray,
    labeled_indices: list[int],
    pseudo_predictions: np.ndarray,
    pseudo_confidences: np.ndarray,
    n_classes: int,
    threshold: float,
    target_total: int,
    max_per_class: int,
) -> tuple[np.ndarray, pd.DataFrame]:
    hybrid_labels = np.full(len(true_labels), -1, dtype=int)
    hybrid_labels[labeled_indices] = true_labels[labeled_indices]

    labeled_set = set(labeled_indices)
    candidates: list[dict[str, Any]] = []

    for index in range(len(true_labels)):
        if index in labeled_set:
            continue

        if pseudo_confidences[index] >= threshold:
            candidates.append(
                {
                    "index": index,
                    "label": int(pseudo_predictions[index]),
                    "confidence": float(pseudo_confidences[index]),
                }
            )

    candidates.sort(
        key=lambda item: item["confidence"],
        reverse=True,
    )

    number_needed = max(0, target_total - len(labeled_indices))
    selected: list[dict[str, Any]] = []
    counts_by_class = {class_id: 0 for class_id in range(n_classes)}

    for candidate in candidates:
        class_id = candidate["label"]

        if counts_by_class[class_id] >= max_per_class:
            continue

        selected.append(candidate)
        counts_by_class[class_id] += 1

        if len(selected) >= number_needed:
            break

    for candidate in selected:
        hybrid_labels[candidate["index"]] = candidate["label"]

    return hybrid_labels, pd.DataFrame(selected)


# ============================================================
# README
# ============================================================


def build_readme_section(
    *,
    info: dict[str, Any],
    train_size: int,
    test_size: int,
    labeled_count: int,
    unlabeled_count: int,
    threshold_results: pd.DataFrame,
    embedding_comparison: pd.DataFrame,
    grid_results: pd.DataFrame,
    class_comparison: pd.DataFrame,
    propagated_distribution: pd.DataFrame,
    hybrid_selection: pd.DataFrame,
    final_comparison: pd.DataFrame,
) -> str:
    best_indices = (
        threshold_results.groupby("threshold")["f1_macro"].idxmax()
    )
    best_threshold_results = threshold_results.loc[
        best_indices
    ].sort_values("threshold")

    best_overall = threshold_results.loc[
        threshold_results["f1_macro"].idxmax()
    ]

    baseline = threshold_results[
        threshold_results["iteration"] == 0
    ].iloc[0]

    best_grid = grid_results.loc[grid_results["f1_macro"].idxmax()]

    cnn_row = embedding_comparison[
        embedding_comparison["representation"] == "SimpleCNN"
    ].iloc[0]

    resnet_row = embedding_comparison[
        embedding_comparison["representation"] == "ResNet18 avgpool"
    ].iloc[0]

    f1_delta_resnet = resnet_row["f1_macro"] - cnn_row["f1_macro"]
    resnet_relation = "améliorent" if f1_delta_resnet > 0 else "n’améliorent pas"

    melanoma = class_comparison[
        class_comparison["class_id"] == 4
    ].iloc[0]

    majority_distribution = propagated_distribution.loc[
        propagated_distribution["count"].idxmax()
    ]

    hybrid_row = final_comparison[
        final_comparison["representation"] == "ResNet18 hybride"
    ].iloc[0]

    hybrid_delta = hybrid_row["f1_macro"] - resnet_row["f1_macro"]
    hybrid_relation = "améliore" if hybrid_delta > 0 else "dégrade"

    threshold_table = threshold_results[
        [
            "threshold",
            "iteration",
            "train_size",
            "pseudo_labels_added",
            "auc",
            "accuracy",
            "f1_macro",
        ]
    ].copy()
    threshold_table.columns = [
        "Seuil",
        "Itération",
        "Taille train",
        "Pseudo-labels ajoutés",
        "AUC",
        "Accuracy",
        "F1 macro",
    ]

    best_threshold_table = best_threshold_results[
        [
            "threshold",
            "iteration",
            "pseudo_labels_added",
            "auc",
            "accuracy",
            "f1_macro",
        ]
    ].copy()
    best_threshold_table.columns = [
        "Seuil",
        "Meilleure itération",
        "Pseudo-labels ajoutés",
        "AUC",
        "Accuracy",
        "F1 macro",
    ]

    embedding_table = embedding_comparison[
        [
            "representation",
            "n_labeled",
            "k",
            "gamma",
            "auc",
            "accuracy",
            "f1_macro",
            "n_iter",
            "converged",
        ]
    ].copy()
    embedding_table.columns = [
        "Représentation",
        "Labels connus",
        "k",
        "Gamma",
        "AUC",
        "Accuracy",
        "F1 macro",
        "Itérations",
        "Convergence",
    ]

    grid_table = grid_results[
        [
            "k",
            "gamma",
            "auc",
            "accuracy",
            "f1_macro",
            "n_iter",
            "converged",
            "repaired_train_rows",
            "repaired_test_rows",
            "elapsed_seconds",
        ]
    ].sort_values(["k", "gamma"]).copy()
    grid_table.columns = [
        "k",
        "Gamma",
        "AUC",
        "Accuracy",
        "F1 macro",
        "Itérations",
        "Convergence",
        "Lignes train réparées",
        "Lignes test réparées",
        "Secondes",
    ]

    class_table = class_comparison[
        [
            "class_id",
            "class_name",
            "cnn_precision",
            "cnn_recall",
            "cnn_f1",
            "resnet_precision",
            "resnet_recall",
            "resnet_f1",
        ]
    ].copy()
    class_table.columns = [
        "Classe",
        "Lésion",
        "Précision CNN",
        "Rappel CNN",
        "F1 CNN",
        "Précision ResNet",
        "Rappel ResNet",
        "F1 ResNet",
    ]

    distribution_table = propagated_distribution[
        ["class_id", "class_name", "count", "percentage"]
    ].copy()
    distribution_table.columns = [
        "Classe",
        "Nom",
        "Nombre propagé",
        "Pourcentage",
    ]

    final_table = final_comparison[
        [
            "representation",
            "n_labeled",
            "k",
            "gamma",
            "auc",
            "accuracy",
            "f1_macro",
            "n_iter",
            "converged",
        ]
    ].copy()
    final_table.columns = [
        "Méthode",
        "Labels connus",
        "k",
        "Gamma",
        "AUC",
        "Accuracy",
        "F1 macro",
        "Itérations",
        "Convergence",
    ]

    pseudo_count = len(hybrid_selection)
    hybrid_total = int(hybrid_row["n_labeled"])

    section = f"""
{AUTO_START}

# Résultats automatiques — apprentissage semi-supervisé sur DermaMNIST

> Cette section est générée par `build_readme.py`. Toute modification
> effectuée entre les deux marqueurs automatiques sera remplacée au prochain lancement.

## 1. Configuration de l’expérience

- Dataset : **DermaMNIST**
- Classes : **{len(info["label"])}**
- Images d’entraînement : **{train_size}**
- Images de test : **{test_size}**
- Images réellement labellisées : **{labeled_count}**
- Images initialement non labellisées : **{unlabeled_count}**
- Sélection initiale : **{N_LABELED_PER_CLASS} images par classe**

## 2. Pseudo-labellisation avec le CNN simple

Garde-fous utilisés :

- seuils comparés : **0,80**, **0,90** et **0,95** ;
- marge top 1 / top 2 : **{PSEUDO_MIN_MARGIN:.2f}** ;
- maximum par classe et par itération : **{PSEUDO_MAX_PER_CLASS}** ;
- maximum ajouté par itération : **{int(PSEUDO_MAX_FRACTION * 100)} %** ;
- maximum d’itérations : **{PSEUDO_MAX_ITERATIONS}**.

### Résultats complets

{markdown_table(threshold_table)}

### Meilleure itération par seuil

{markdown_table(best_threshold_table)}

La baseline supervisée obtient une AUC de **{baseline["auc"]:.4f}**,
une accuracy de **{baseline["accuracy"]:.4f}** et un F1 macro de
**{baseline["f1_macro"]:.4f}**.

La meilleure configuration globale selon le F1 macro utilise un seuil de
**{best_overall["threshold"]:.2f}** à l’itération
**{int(best_overall["iteration"])}**. Elle obtient :

- AUC : **{best_overall["auc"]:.4f}**
- Accuracy : **{best_overall["accuracy"]:.4f}**
- F1 macro : **{best_overall["f1_macro"]:.4f}**
- Taille du train : **{int(best_overall["train_size"])}**
- Pseudo-labels ajoutés pendant cette itération :
  **{int(best_overall["pseudo_labels_added"])}**

Par rapport à la baseline, les écarts sont :

- AUC : **{best_overall["auc"] - baseline["auc"]:+.4f}**
- Accuracy : **{best_overall["accuracy"] - baseline["accuracy"]:+.4f}**
- F1 macro : **{best_overall["f1_macro"] - baseline["f1_macro"]:+.4f}**

![Évolution du F1 macro](figures/pseudo_f1_macro.png)

![Évolution de l'accuracy](figures/pseudo_accuracy.png)

## 3. Propagation de labels : CNN simple contre ResNet18

Paramètres communs :

- `k = {BASE_K}`
- `gamma = {BASE_GAMMA}`
- `alpha = {LABEL_SPREADING_ALPHA}`
- labels initiaux : **{labeled_count}**

Les embeddings du CNN simple ont une dimension de **1 568**.
Les embeddings ResNet18 extraits après `avgpool` ont une dimension de **512**.

{markdown_table(embedding_table)}

Selon le F1 macro, les embeddings ResNet18 **{resnet_relation}** la
propagation par rapport au CNN simple. L’écart est de
**{f1_delta_resnet:+.4f}**.

## 4. Analyse par classe

{markdown_table(class_table)}

Pour le mélanome, classe 4 :

- F1 CNN : **{melanoma["cnn_f1"]:.4f}**
- Rappel CNN : **{melanoma["cnn_recall"]:.4f}**
- F1 ResNet : **{melanoma["resnet_f1"]:.4f}**
- Rappel ResNet : **{melanoma["resnet_recall"]:.4f}**

![Matrice de confusion ResNet18](figures/confusion_resnet.png)

## 5. Influence de k et gamma sur ResNet18

Valeurs testées :

- `k ∈ {{5, 10, 15}}`
- `gamma ∈ {{0.5, 1.0, 2.0}}`
- `alpha = {LABEL_SPREADING_ALPHA}`

{markdown_table(grid_table)}

La meilleure configuration selon le F1 macro est :

- `k = {int(best_grid["k"])}`
- `gamma = {best_grid["gamma"]:.1f}`
- AUC : **{best_grid["auc"]:.4f}**
- Accuracy : **{best_grid["accuracy"]:.4f}**
- F1 macro : **{best_grid["f1_macro"]:.4f}**
- Itérations avant arrêt : **{int(best_grid["n_iter"])}**
- Convergence : **{bool(best_grid["converged"])}**

![Effet de k et gamma sur le F1](figures/resnet_grid_f1_macro.png)

![Effet de k et gamma sur la convergence](figures/resnet_grid_n_iter.png)

## 6. Distribution des labels propagés

{markdown_table(distribution_table, float_digits=2)}

La classe la plus représentée après propagation est la classe
**{int(majority_distribution["class_id"])} —
{majority_distribution["class_name"]}**, avec
**{int(majority_distribution["count"])} images**, soit
**{majority_distribution["percentage"]:.2f} %** des labels propagés.

![Distribution des labels propagés](figures/resnet_propagated_distribution.png)

## 7. Approche hybride

L’approche hybride associe les **{labeled_count} vrais labels** aux
pseudo-labels produits par le CNN avec un seuil de **{HYBRID_THRESHOLD:.2f}**.

- Pseudo-labels effectivement ajoutés : **{pseudo_count}**
- Total de nœuds labellisés avant propagation : **{hybrid_total}**
- Objectif demandé : environ **{HYBRID_TARGET_TOTAL} nœuds**

{markdown_table(final_table)}

L’approche hybride **{hybrid_relation}** le F1 macro de
**{hybrid_delta:+.4f}** par rapport à ResNet18 avec seulement
{labeled_count} vrais labels.

## 8. Conclusion

La pseudo-labellisation améliore le modèle supervisé initial, mais la
meilleure itération n’est pas nécessairement la dernière. Une baisse du
F1 macro malgré une AUC stable ou croissante signale que les nouveaux
pseudo-labels peuvent renforcer les erreurs ou les classes majoritaires.

Pour la propagation, la comparaison CNN / ResNet doit être interprétée
avec le F1 macro et les scores par classe, en particulier le rappel du
mélanome. Une accuracy élevée ne suffit pas à garantir une amélioration
équilibrée des sept classes.

L’analyse de `k` et `gamma` montre que la structure du graphe influence
à la fois la diffusion des labels, la convergence et les performances.
Enfin, l’approche hybride n’est utile que si les pseudo-labels ajoutés
sont suffisamment fiables et correctement répartis entre les classes.

{AUTO_END}
"""
    return section.strip() + "\n"


def update_readme(readme_path: Path, generated_section: str) -> None:
    if readme_path.exists():
        current = readme_path.read_text(encoding="utf-8")
    else:
        current = (
            "# Semi-supervised learning sur DermaMNIST\n\n"
            "Expérimentations de pseudo-labellisation, embeddings et propagation de labels.\n"
        )

    if AUTO_START in current and AUTO_END in current:
        prefix = current.split(AUTO_START, 1)[0].rstrip()
        suffix = current.split(AUTO_END, 1)[1].lstrip()
        updated = (
            prefix
            + "\n\n"
            + generated_section
            + ("\n" + suffix if suffix else "")
        )
    else:
        updated = current.rstrip() + "\n\n" + generated_section

    readme_path.write_text(updated.rstrip() + "\n", encoding="utf-8")


# ============================================================
# Pipeline principal
# ============================================================


def main() -> int:
    args = parse_args()
    paths = make_paths(args.project_root)
    set_reproducibility(SEED)
    device = get_device()

    print_section("CONFIGURATION")
    print(f"Projet : {paths.root}")
    print(f"Appareil : {device}")

    data_class, info, n_channels, n_classes = load_dataset_configuration()
    cnn_train_transform, cnn_test_transform = make_cnn_transforms()

    label_dataset = data_class(
        split="train",
        transform=cnn_test_transform,
        download=True,
    )
    test_label_dataset = data_class(
        split="test",
        transform=cnn_test_transform,
        download=True,
    )

    y_train_true = np.asarray(label_dataset.labels).reshape(-1).astype(int)
    y_test_true = np.asarray(test_label_dataset.labels).reshape(-1).astype(int)

    labeled_indices, unlabeled_indices = create_labeled_indices(
        y_train_true,
        n_classes,
        SEED,
    )

    print(f"Train : {len(y_train_true)}")
    print(f"Test : {len(y_test_true)}")
    print(f"Labellisées : {len(labeled_indices)}")
    print(f"Non labellisées : {len(unlabeled_indices)}")

    # --------------------------------------------------------
    # 1. Comparaison des seuils de pseudo-labellisation
    # --------------------------------------------------------

    print_section("PSEUDO-LABELLISATION")

    threshold_frames: list[pd.DataFrame] = []
    pseudo_states: dict[float, dict[int, dict[str, torch.Tensor]]] = {}
    pseudo_final_models: dict[float, nn.Module] = {}

    for threshold in PSEUDO_THRESHOLDS:
        print_section(f"SEUIL {threshold:.2f}")

        frame, states, final_model = run_pseudo_experiment(
            data_class=data_class,
            train_transform=cnn_train_transform,
            test_transform=cnn_test_transform,
            n_channels=n_channels,
            n_classes=n_classes,
            labeled_indices=labeled_indices,
            unlabeled_indices=unlabeled_indices,
            threshold=threshold,
            device=device,
        )

        threshold_frames.append(frame)
        pseudo_states[threshold] = states
        pseudo_final_models[threshold] = final_model

    threshold_results = pd.concat(
        threshold_frames,
        ignore_index=True,
    )

    threshold_results.to_csv(
        paths.results / "pseudo_threshold_results.csv",
        index=False,
    )

    save_threshold_figures(threshold_results, paths.figures)

    # --------------------------------------------------------
    # 2. CNN baseline pour embeddings
    # --------------------------------------------------------

    print_section("CNN SIMPLE — ENTRAÎNEMENT ET EMBEDDINGS")
    set_reproducibility(SEED)

    cnn_train_dataset = data_class(
        split="train",
        transform=cnn_train_transform,
        download=True,
    )
    cnn_embedding_train_dataset = data_class(
        split="train",
        transform=cnn_test_transform,
        download=True,
    )
    cnn_embedding_test_dataset = data_class(
        split="test",
        transform=cnn_test_transform,
        download=True,
    )

    cnn_model = SimpleCNN(
        in_channels=n_channels,
        num_classes=n_classes,
    ).to(device)

    cnn_optimizer = torch.optim.Adam(cnn_model.parameters(), lr=0.001)
    cnn_criterion = nn.CrossEntropyLoss()

    cnn_labeled_loader = DataLoader(
        Subset(cnn_train_dataset, labeled_indices),
        batch_size=CNN_BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        generator=torch.Generator().manual_seed(SEED),
    )

    train_classifier(
        cnn_model,
        cnn_labeled_loader,
        cnn_optimizer,
        cnn_criterion,
        epochs=CNN_BASELINE_EPOCHS,
        prefix="CNN baseline",
    )

    torch.save(
        cnn_model.state_dict(),
        paths.models / "simple_cnn_baseline.pth",
    )

    cnn_embedding_model = SimpleCNNEmbeddingExtractor(cnn_model).to(device)
    cnn_embedding_model.eval()

    cnn_embedding_train_loader = DataLoader(
        cnn_embedding_train_dataset,
        batch_size=EMBEDDING_BATCH_SIZE,
        shuffle=False,
        num_workers=0,
    )
    cnn_embedding_test_loader = DataLoader(
        cnn_embedding_test_dataset,
        batch_size=EMBEDDING_BATCH_SIZE,
        shuffle=False,
        num_workers=0,
    )

    (
        cnn_train_embeddings,
        cnn_test_embeddings,
        cnn_train_labels,
        cnn_test_labels,
    ) = load_or_compute_embeddings(
        model=cnn_embedding_model,
        train_loader=cnn_embedding_train_loader,
        test_loader=cnn_embedding_test_loader,
        device=device,
        train_path=paths.embeddings / "cnn_train_embeddings.npy",
        test_path=paths.embeddings / "cnn_test_embeddings.npy",
        train_labels_path=paths.embeddings / "cnn_train_labels.npy",
        test_labels_path=paths.embeddings / "cnn_test_labels.npy",
        label="SimpleCNN",
        force=args.force_embeddings,
    )

    cnn_train_embeddings = normalize(
        cnn_train_embeddings,
        norm="l2",
    ).astype(np.float32)
    cnn_test_embeddings = normalize(
        cnn_test_embeddings,
        norm="l2",
    ).astype(np.float32)

    # --------------------------------------------------------
    # 3. ResNet18 embeddings
    # --------------------------------------------------------

    print_section("RESNET18 — EMBEDDINGS AVGPOOL")

    resnet_weights = ResNet18_Weights.DEFAULT
    resnet_transform = resnet_weights.transforms()

    resnet_model = resnet18(weights=resnet_weights)
    resnet_model.fc = nn.Identity()
    resnet_model = resnet_model.to(device)
    resnet_model.eval()

    resnet_train_dataset = data_class(
        split="train",
        transform=resnet_transform,
        download=True,
    )
    resnet_test_dataset = data_class(
        split="test",
        transform=resnet_transform,
        download=True,
    )

    resnet_train_loader = DataLoader(
        resnet_train_dataset,
        batch_size=EMBEDDING_BATCH_SIZE,
        shuffle=False,
        num_workers=0,
    )
    resnet_test_loader = DataLoader(
        resnet_test_dataset,
        batch_size=EMBEDDING_BATCH_SIZE,
        shuffle=False,
        num_workers=0,
    )

    (
        resnet_train_embeddings,
        resnet_test_embeddings,
        resnet_train_labels,
        resnet_test_labels,
    ) = load_or_compute_embeddings(
        model=resnet_model,
        train_loader=resnet_train_loader,
        test_loader=resnet_test_loader,
        device=device,
        train_path=paths.embeddings / "resnet18_train_embeddings.npy",
        test_path=paths.embeddings / "resnet18_test_embeddings.npy",
        train_labels_path=paths.embeddings / "resnet18_train_labels.npy",
        test_labels_path=paths.embeddings / "resnet18_test_labels.npy",
        label="ResNet18",
        force=args.force_embeddings,
    )

    resnet_train_embeddings = normalize(
        resnet_train_embeddings,
        norm="l2",
    ).astype(np.float32)
    resnet_test_embeddings = normalize(
        resnet_test_embeddings,
        norm="l2",
    ).astype(np.float32)

    if not np.array_equal(cnn_train_labels, resnet_train_labels):
        raise RuntimeError("Les labels train CNN et ResNet ne sont pas alignés.")

    if not np.array_equal(cnn_test_labels, resnet_test_labels):
        raise RuntimeError("Les labels test CNN et ResNet ne sont pas alignés.")

    y_semi_supervised = np.full(
        len(y_train_true),
        -1,
        dtype=int,
    )
    y_semi_supervised[labeled_indices] = y_train_true[labeled_indices]

    # --------------------------------------------------------
    # 4. Propagation de référence
    # --------------------------------------------------------

    print_section("LABEL SPREADING — COMPARAISON CNN / RESNET")

    cnn_base = run_label_spreading_experiment(
        train_embeddings=cnn_train_embeddings,
        test_embeddings=cnn_test_embeddings,
        semi_supervised_labels=y_semi_supervised,
        y_test=y_test_true,
        k=BASE_K,
        gamma=BASE_GAMMA,
        alpha=LABEL_SPREADING_ALPHA,
        experiment_name="SimpleCNN",
    )

    resnet_base = run_label_spreading_experiment(
        train_embeddings=resnet_train_embeddings,
        test_embeddings=resnet_test_embeddings,
        semi_supervised_labels=y_semi_supervised,
        y_test=y_test_true,
        k=BASE_K,
        gamma=BASE_GAMMA,
        alpha=LABEL_SPREADING_ALPHA,
        experiment_name="ResNet18 avgpool",
    )

    embedding_comparison = pd.DataFrame(
        [
            cnn_base["result"],
            resnet_base["result"],
        ]
    )
    embedding_comparison.to_csv(
        paths.results / "embedding_comparison.csv",
        index=False,
    )

    # --------------------------------------------------------
    # 5. Analyse par classe
    # --------------------------------------------------------

    class_names = [
        info["label"][str(class_id)]
        for class_id in range(n_classes)
    ]

    cnn_report = classification_report(
        y_test_true,
        cnn_base["predictions"],
        labels=list(range(n_classes)),
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )

    resnet_report = classification_report(
        y_test_true,
        resnet_base["predictions"],
        labels=list(range(n_classes)),
        target_names=class_names,
        output_dict=True,
        zero_division=0,
    )

    class_rows: list[dict[str, Any]] = []

    for class_id, class_name in enumerate(class_names):
        class_rows.append(
            {
                "class_id": class_id,
                "class_name": class_name,
                "cnn_precision": cnn_report[class_name]["precision"],
                "cnn_recall": cnn_report[class_name]["recall"],
                "cnn_f1": cnn_report[class_name]["f1-score"],
                "resnet_precision": resnet_report[class_name]["precision"],
                "resnet_recall": resnet_report[class_name]["recall"],
                "resnet_f1": resnet_report[class_name]["f1-score"],
                "support": resnet_report[class_name]["support"],
            }
        )

    class_comparison = pd.DataFrame(class_rows)
    class_comparison.to_csv(
        paths.results / "class_comparison.csv",
        index=False,
    )

    save_confusion_figure(
        y_test_true,
        resnet_base["predictions"],
        n_classes,
        paths.figures / "confusion_resnet.png",
        "Matrice de confusion — ResNet18 + LabelSpreading",
    )

    # --------------------------------------------------------
    # 6. Grille k / gamma
    # --------------------------------------------------------

    print_section("LABEL SPREADING — GRILLE K / GAMMA")

    grid_rows: list[dict[str, Any]] = []

    for k_value in GRID_K_VALUES:
        for gamma_value in GRID_GAMMA_VALUES:
            output = run_label_spreading_experiment(
                train_embeddings=resnet_train_embeddings,
                test_embeddings=resnet_test_embeddings,
                semi_supervised_labels=y_semi_supervised,
                y_test=y_test_true,
                k=k_value,
                gamma=gamma_value,
                alpha=LABEL_SPREADING_ALPHA,
                experiment_name="ResNet18 avgpool",
            )
            grid_rows.append(output["result"])

    grid_results = pd.DataFrame(grid_rows)
    grid_results.to_csv(
        paths.results / "resnet_grid_results.csv",
        index=False,
    )
    save_grid_figures(grid_results, paths.figures)

    # --------------------------------------------------------
    # 7. Distribution propagée
    # --------------------------------------------------------

    unlabeled_mask = y_semi_supervised == -1
    propagated_labels = resnet_base["model"].transduction_[unlabeled_mask]

    counts = np.bincount(
        propagated_labels.astype(int),
        minlength=n_classes,
    )
    percentages = counts / max(counts.sum(), 1) * 100

    propagated_distribution = pd.DataFrame(
        {
            "class_id": range(n_classes),
            "class_name": class_names,
            "count": counts,
            "percentage": percentages,
        }
    )
    propagated_distribution.to_csv(
        paths.results / "propagated_distribution.csv",
        index=False,
    )

    save_distribution_figure(
        propagated_distribution,
        paths.figures / "resnet_propagated_distribution.png",
        "Distribution des labels propagés — ResNet18",
    )

    # --------------------------------------------------------
    # 8. Hybride avec modèle seuil 0.95
    # --------------------------------------------------------

    print_section("APPROCHE HYBRIDE")

    pseudo_model = SimpleCNN(
        in_channels=n_channels,
        num_classes=n_classes,
    ).to(device)

    preferred_state = pseudo_states[0.95].get(2)

    if preferred_state is None:
        available_iteration = max(pseudo_states[0.95])
        preferred_state = pseudo_states[0.95][available_iteration]
        print(
            "Itération 2 indisponible pour le seuil 0.95. "
            f"Utilisation de l’itération {available_iteration}."
        )

    pseudo_model.load_state_dict(preferred_state)
    pseudo_model.eval()

    torch.save(
        pseudo_model.state_dict(),
        paths.models / "pseudo_label_model_threshold_095.pth",
    )

    pseudo_prediction_dataset = data_class(
        split="train",
        transform=cnn_test_transform,
        download=True,
    )

    pseudo_confidences, pseudo_predictions = predict_confident_labels(
        pseudo_model,
        pseudo_prediction_dataset,
        device,
    )

    y_hybrid, hybrid_selection = create_hybrid_labels(
        true_labels=y_train_true,
        labeled_indices=labeled_indices,
        pseudo_predictions=pseudo_predictions,
        pseudo_confidences=pseudo_confidences,
        n_classes=n_classes,
        threshold=HYBRID_THRESHOLD,
        target_total=HYBRID_TARGET_TOTAL,
        max_per_class=HYBRID_MAX_PER_CLASS,
    )

    hybrid_selection.to_csv(
        paths.results / "hybrid_selected_pseudo_labels.csv",
        index=False,
    )

    hybrid_output = run_label_spreading_experiment(
        train_embeddings=resnet_train_embeddings,
        test_embeddings=resnet_test_embeddings,
        semi_supervised_labels=y_hybrid,
        y_test=y_test_true,
        k=BASE_K,
        gamma=BASE_GAMMA,
        alpha=LABEL_SPREADING_ALPHA,
        experiment_name="ResNet18 hybride",
    )

    final_comparison = pd.DataFrame(
        [
            cnn_base["result"],
            resnet_base["result"],
            hybrid_output["result"],
        ]
    )
    final_comparison.to_csv(
        paths.results / "final_comparison.csv",
        index=False,
    )

    # --------------------------------------------------------
    # 9. README
    # --------------------------------------------------------

    print_section("MISE À JOUR DU README")

    generated_section = build_readme_section(
        info=info,
        train_size=len(y_train_true),
        test_size=len(y_test_true),
        labeled_count=len(labeled_indices),
        unlabeled_count=len(unlabeled_indices),
        threshold_results=threshold_results,
        embedding_comparison=embedding_comparison,
        grid_results=grid_results,
        class_comparison=class_comparison,
        propagated_distribution=propagated_distribution,
        hybrid_selection=hybrid_selection,
        final_comparison=final_comparison,
    )

    update_readme(paths.readme, generated_section)

    summary = {
        "device": str(device),
        "train_size": len(y_train_true),
        "test_size": len(y_test_true),
        "labeled_count": len(labeled_indices),
        "unlabeled_count": len(unlabeled_indices),
        "readme": str(paths.readme),
    }

    (paths.results / "run_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print(f"README mis à jour : {paths.readme}")
    print(f"Résultats CSV : {paths.results}")
    print(f"Figures : {paths.figures}")
    print("Terminé.")

    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\nExécution interrompue par l’utilisateur.", file=sys.stderr)
        raise SystemExit(130)
    except Exception as error:
        print(
            f"\nERREUR : {type(error).__name__}: {error}",
            file=sys.stderr,
        )
        raise
