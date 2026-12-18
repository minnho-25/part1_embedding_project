
"""
Analyze four name embeddings for Part I of the Big Financial Data assignment.

Input:
    embeddings.json

Outputs:
    - cosine_similarity_matrix.csv
    - pca_2d.png
    - pca_3d.png
    - tsne_2d.png
    - part1_results.txt
"""

import csv
import json
import math
import sys
import inspect
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from sklearn.decomposition import PCA
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.manifold import TSNE


BASE_DIR = Path(__file__).resolve().parent
INPUT_FILE = BASE_DIR / "embeddings.json"
EXPECTED_PEOPLE = 4


# ==========================================================
# 1. LOAD AND VALIDATE DATA
# ==========================================================

def load_and_validate():
    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Khong tim thay {INPUT_FILE.name}. "
            "Hay sao chep embeddings_template.json thanh embeddings.json."
        )

    data = json.loads(INPUT_FILE.read_text(encoding="utf-8"))
    people = data.get("people")
    expected_dimension = int(data.get("expected_dimension", 384))

    if not isinstance(people, list) or len(people) != EXPECTED_PEOPLE:
        raise ValueError("Can dung chinh xac 4 nguoi.")

    self_indices = [
        i for i, person in enumerate(people)
        if person.get("role") == "me"
    ]

    if len(self_indices) != 1:
        raise ValueError("Phai co dung 1 nguoi co role='me'.")

    names = []
    vectors = []

    for index, person in enumerate(people, start=1):
        name = str(person.get("name", "")).strip()
        vector = person.get("vector")

        if not name or name.startswith("<"):
            raise ValueError(f"Nguoi thu {index}: hay dien ten that.")

        if not isinstance(vector, list) or not vector:
            raise ValueError(f"Vector cua '{name}' dang rong.")

        try:
            arr = np.asarray(vector, dtype=float)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"Vector cua '{name}' co gia tri khong phai so."
            ) from exc

        if arr.ndim != 1 or len(arr) != expected_dimension:
            raise ValueError(
                f"Vector cua '{name}' khong co {expected_dimension} chieu."
            )

        if not np.all(np.isfinite(arr)):
            raise ValueError(f"Vector cua '{name}' co NaN/Infinity.")

        if float(np.linalg.norm(arr)) <= 1e-12:
            raise ValueError(f"Vector cua '{name}' la vector 0.")

        names.append(name)
        vectors.append(arr)

    if len(set(names)) != len(names):
        raise ValueError("Ten bi trung. Hay kiem tra lai 4 ten.")

    return data, names, np.vstack(vectors), self_indices[0]


# ==========================================================
# 2. COSINE SIMILARITY
# ==========================================================

def save_similarity(names, matrix, me_index):

    csv_path = BASE_DIR / "cosine_similarity_matrix.csv"

    with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["Name", *names])

        for name, row in zip(names, matrix):
            writer.writerow([
                name,
                *[f"{value:.6f}" for value in row]
            ])

    ranking = [
        (names[i], float(matrix[me_index, i]))
        for i in range(len(names))
        if i != me_index
    ]

    ranking.sort(key=lambda item: item[1], reverse=True)

    return csv_path, ranking


# ==========================================================
# 3. PCA VISUALIZATION
# ==========================================================

def plot_pca(names, vectors):

    # PCA 2D
    pca_2d = PCA(n_components=2)
    coords_2d = pca_2d.fit_transform(vectors)

    fig, ax = plt.subplots(figsize=(9, 6))

    ax.scatter(
        coords_2d[:, 0],
        coords_2d[:, 1],
        color="black"
    )

    for i, name in enumerate(names):
        ax.annotate(
            name,
            (coords_2d[i, 0], coords_2d[i, 1]),
            xytext=(6, 6),
            textcoords="offset points"
        )

    ax.set_title("PCA 2D - Name Embeddings")
    ax.set_xlabel(
        f"PC1 ({pca_2d.explained_variance_ratio_[0] * 100:.2f}%)"
    )
    ax.set_ylabel(
        f"PC2 ({pca_2d.explained_variance_ratio_[1] * 100:.2f}%)"
    )
    ax.grid(True, alpha=0.25)

    fig.tight_layout()

    path_2d = BASE_DIR / "pca_2d.png"
    fig.savefig(path_2d, dpi=300, bbox_inches="tight")
    plt.close(fig)

    # PCA 3D
    pca_3d = PCA(n_components=3)
    coords_3d = pca_3d.fit_transform(vectors)

    fig = plt.figure(figsize=(9, 7))
    ax = fig.add_subplot(111, projection="3d")

    ax.scatter(
        coords_3d[:, 0],
        coords_3d[:, 1],
        coords_3d[:, 2],
        color="black"
    )

    for i, name in enumerate(names):
        ax.text(
            coords_3d[i, 0],
            coords_3d[i, 1],
            coords_3d[i, 2],
            name
        )

    ax.set_title("PCA 3D - Name Embeddings")

    ax.set_xlabel(
        f"PC1 ({pca_3d.explained_variance_ratio_[0] * 100:.2f}%)"
    )
    ax.set_ylabel(
        f"PC2 ({pca_3d.explained_variance_ratio_[1] * 100:.2f}%)"
    )
    ax.set_zlabel(
        f"PC3 ({pca_3d.explained_variance_ratio_[2] * 100:.2f}%)"
    )

    path_3d = BASE_DIR / "pca_3d.png"

    fig.tight_layout()
    fig.savefig(path_3d, dpi=300, bbox_inches="tight")
    plt.close(fig)

    return (
        path_2d,
        path_3d,
        pca_2d.explained_variance_ratio_,
        pca_3d.explained_variance_ratio_
    )


# ==========================================================
# 4. t-SNE VISUALIZATION
# ==========================================================

def plot_tsne(names, vectors):

    # Set parameters
    perplexity = 2
    iterations = 1000

    if perplexity >= len(vectors):
        raise ValueError(
            "Perplexity phai nho hon so luong vector."
        )

    # Support different scikit-learn versions
    tsne_params = {
        "n_components": 2,
        "perplexity": perplexity,
        "random_state": 42,
        "init": "random",
        "learning_rate": "auto",
        "metric": "cosine",
        "method": "exact"
    }

    if "max_iter" in inspect.signature(TSNE).parameters:
        tsne_params["max_iter"] = iterations
    else:
        tsne_params["n_iter"] = iterations

    # Apply t-SNE
    tsne = TSNE(**tsne_params)
    coords = tsne.fit_transform(vectors)

    # Markers for black-and-white printing
    markers = ["o", "s", "^", "D"]

    offsets = [
        (-10, 14),
        (12, 12),
        (-8, -23),
        (12, -14)
    ]

    horizontal_alignments = ["right", "left", "right", "left"]
    vertical_alignments = ["bottom", "bottom", "top", "top"]

    # Create professional chart
    fig, ax = plt.subplots(figsize=(8.2, 8.0))
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    for i, (name, (x, y)) in enumerate(zip(names, coords)):

        ax.scatter(
            x,
            y,
            s=145,
            marker=markers[i % len(markers)],
            facecolors="white",
            edgecolors="black",
            linewidths=1.7,
            zorder=4
        )

        ax.annotate(
            name,
            xy=(x, y),
            xytext=offsets[i % len(offsets)],
            textcoords="offset points",
            ha=horizontal_alignments[i % len(horizontal_alignments)],
            va=vertical_alignments[i % len(vertical_alignments)],
            fontsize=10.5,
            color="black",
            bbox={
                "boxstyle": "round,pad=0.28",
                "facecolor": "white",
                "edgecolor": "0.55",
                "linewidth": 0.7
            },
            arrowprops={
                "arrowstyle": "-",
                "color": "0.30",
                "linewidth": 0.8,
                "shrinkA": 3,
                "shrinkB": 7
            },
            zorder=5
        )

    # Axes and grid
    ax.axhline(
        0, color="0.45",
        linewidth=0.8,
        linestyle=(0, (4, 3))
    )
    ax.axvline(
        0, color="0.45",
        linewidth=0.8,
        linestyle=(0, (4, 3))
    )

    ax.grid(
        True,
        color="0.84",
        linewidth=0.65,
        linestyle=":"
    )

    ax.set_axisbelow(True)
    ax.margins(0.18)
    ax.set_aspect("equal", adjustable="datalim")

    ax.set_xlabel("t-SNE Component 1", fontsize=11)
    ax.set_ylabel("t-SNE Component 2", fontsize=11)

    ax.set_title(
        "t-SNE Visualization of Name Embeddings",
        fontsize=14,
        fontweight="bold",
        pad=18
    )

    ax.text(
        0.5,
        1.015,
        "384 dimensions to 2 dimensions | "
        "Metric: cosine | Perplexity: 2",
        transform=ax.transAxes,
        ha="center",
        fontsize=9.5,
        color="0.25"
    )

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.text(
        0.5,
        0.035,
        "Note: t-SNE distances are used for visualization "
        "and do not replace cosine similarity in the original space.",
        ha="center",
        fontsize=8,
        color="0.25"
    )

    fig.subplots_adjust(
        left=0.13,
        right=0.96,
        top=0.88,
        bottom=0.13
    )

    # Save chart
    tsne_path = BASE_DIR / "tsne_2d.png"

    fig.savefig(
        tsne_path,
        dpi=600,
        facecolor="white",
        bbox_inches="tight"
    )

    plt.close(fig)

    return tsne_path, coords, perplexity, iterations


# ==========================================================
# 5. CREATE TEXT REPORT
# ==========================================================

def save_report(
    data,
    names,
    vectors,
    matrix,
    ranking,
    var2,
    var3,
    tsne_coords,
    perplexity,
    iterations
):

    report_path = BASE_DIR / "part1_results.txt"

    with report_path.open("w", encoding="utf-8") as f:

        f.write("PART I - NAME EMBEDDING ANALYSIS\n")
        f.write("=" * 55 + "\n")

        f.write(f"Model: {data.get('model', 'Not specified')}\n")
        f.write(f"Vector dimension: {vectors.shape[1]}\n")
        f.write("Number of people: 4 (1 self + 3 others)\n\n")

        # Cosine Similarity Matrix
        f.write("COSINE SIMILARITY MATRIX\n")
        f.write("Rows and columns follow this order: ")
        f.write(", ".join(names) + "\n")

        f.write("\t" + "\t".join(names) + "\n")

        for name, row in zip(names, matrix):
            f.write(
                name + "\t" +
                "\t".join(f"{v:.6f}" for v in row) + "\n"
            )

        # Ranking
        f.write("\nSIMILARITY TO SELF (descending)\n")

        for rank, (name, score) in enumerate(ranking, start=1):
            f.write(f"{rank}. {name}: {score:.6f}\n")

        f.write(
            f"\nClosest name by cosine similarity: "
            f"{ranking[0][0]} ({ranking[0][1]:.6f})\n"
        )

        # PCA Results
        f.write("\nPCA EXPLAINED VARIANCE\n")
        f.write("-" * 35 + "\n")

        for i, value in enumerate(var2, start=1):
            f.write(f"PCA 2D - PC{i}: {value * 100:.2f}%\n")

        f.write(
            f"PCA 2D - Total: {sum(var2) * 100:.2f}%\n"
        )

        for i, value in enumerate(var3, start=1):
            f.write(f"PCA 3D - PC{i}: {value * 100:.2f}%\n")

        f.write(
            f"PCA 3D - Total: {sum(var3) * 100:.2f}%\n"
        )

        # t-SNE Results
        f.write("\nTSNE RESULTS\n")
        f.write("-" * 35 + "\n")

        f.write("Method: t-SNE\n")
        f.write(f"Original dimension: {vectors.shape[1]}\n")
        f.write("Reduced dimension: 2\n")
        f.write("Metric: cosine\n")
        f.write(f"Perplexity: {perplexity}\n")
        f.write("Random state: 42\n")
        f.write(f"Iterations: {iterations}\n")

        f.write("\nCoordinates:\n")

        for name, point in zip(names, tsne_coords):
            f.write(
                f"- {name}: "
                f"({point[0]:.6f}, {point[1]:.6f})\n"
            )

        f.write("\nOutput file:\n")
        f.write("- tsne_2d.png\n")

        # General note
        f.write(
            "\nNote: The closest person is determined from "
            "the original full-dimensional vectors, "
            "not visual distance in PCA or t-SNE plots.\n"
        )

    return report_path


# ==========================================================
# 6. MAIN PROGRAM
# ==========================================================

def main():

    # Load and validate embeddings
    data, names, vectors, me_index = load_and_validate()

    # Cosine Similarity
    matrix = cosine_similarity(vectors)
    csv_path, ranking = save_similarity(
        names, matrix, me_index
    )

    # PCA
    path_2d, path_3d, var2, var3 = plot_pca(
        names, vectors
    )

    # t-SNE
    tsne_path, tsne_coords, perplexity, iterations = plot_tsne(
        names, vectors
    )

    # Save complete report
    report_path = save_report(
        data,
        names,
        vectors,
        matrix,
        ranking,
        var2,
        var3,
        tsne_coords,
        perplexity,
        iterations
    )

    # Display results
    print("\nAnalysis completed.")
    print(f"Model: {data.get('model', 'Not specified')}")
    print(f"Vector dimension: {vectors.shape[1]}")

    print("\nCosine similarity to your name:")

    for rank, (name, score) in enumerate(ranking, start=1):
        print(f"  {rank}. {name}: {score:.6f}")

    print(
        f"\nClosest name: {ranking[0][0]} "
        f"({ranking[0][1]:.6f})"
    )

    print("\nPCA explained variance:")
    print(f"  PCA 2D: {sum(var2) * 100:.2f}%")
    print(f"  PCA 3D: {sum(var3) * 100:.2f}%")

    print("\nt-SNE coordinates:")

    for name, point in zip(names, tsne_coords):
        print(
            f"  {name}: "
            f"({point[0]:.6f}, {point[1]:.6f})"
        )

    print("\nFiles created:")

    for path in [
        csv_path,
        path_2d,
        path_3d,
        tsne_path,
        report_path
    ]:
        print(f"  - {path.name}")


if __name__ == "__main__":

    try:
        main()

    except Exception as exc:
        print(f"ERROR: {exc}")
        sys.exit(1)
