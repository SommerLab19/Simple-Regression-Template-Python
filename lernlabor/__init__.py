"""Gemeinsame Helfer der Lern-Notebooks: Daten, Diagrammstil und Gütemaße."""
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap
from sklearn.datasets import load_breast_cancer, load_diabetes
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"

DATA = Path(__file__).parent.parent / "daten"

TARGET = "progression"
FEATURES = ["age", "sex", "bmi", "bp", "total_chol", "ldl", "hdl",
            "chol_hdl_ratio", "log_triglycerides", "glucose"]


def set_style():
    """Einheitlicher, ruhiger Stil für alle Diagramme."""
    plt.rcParams.update({
        "figure.figsize": (8, 4.5), "figure.dpi": 100, "figure.constrained_layout.use": True,
        "figure.facecolor": "white", "axes.facecolor": "white",
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.edgecolor": MUTED, "axes.labelcolor": MUTED, "axes.titlecolor": INK,
        "axes.titlesize": 12, "axes.titlelocation": "left",
        "axes.grid": True, "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.8,
        "xtick.color": MUTED, "ytick.color": MUTED,
        "axes.prop_cycle": plt.cycler(color=[BLUE, ORANGE, AQUA]),
        "lines.linewidth": 2, "legend.frameon": False, "legend.labelcolor": INK,
    })


def load_diabetes_data():
    """442 Patienten, 10 Merkmale in Originaleinheiten, Zielgröße in der letzten Spalte."""
    data = load_diabetes(as_frame=True, scaled=False)
    df = data.data.copy()
    df.columns = FEATURES
    df[TARGET] = data.target
    return df


def split(df, features=None, test_size=0.2, seed=0):
    """Teilt in X_train, X_test, y_train, y_test; der feste Seed macht es wiederholbar."""
    features = [c for c in df.columns if c != TARGET] if features is None else features
    return train_test_split(df[features], df[TARGET], test_size=test_size, random_state=seed)


def load_ads_data():
    """400 Nutzer: Alter, Gehalt und ob sie nach einer Anzeige gekauft haben (1 = ja)."""
    df = pd.read_csv(DATA / "Social_Network_Ads.csv")
    df.columns = ["age", "salary", "purchased"]
    return df


def load_tumor_data():
    """569 Gewebeproben mit 30 Messwerten, letzte Spalte: 1 = bösartig, 0 = gutartig."""
    data = load_breast_cancer(as_frame=True)
    return data.data.assign(malignant=1 - data.target)      # im Original ist 0 = bösartig


def load_cell_data():
    """683 Zellproben, 9 Merkmale von 1 bis 10, letzte Spalte: 1 = bösartig. Ohne die Patientennummer."""
    df = pd.read_csv(DATA / "Breast_Cancer_Cytology.csv")
    return df.drop(columns=["Sample code number", "Class"]).assign(malignant=(df["Class"] == 4).astype(int))


def load_mall_data():
    """200 Kunden eines Einkaufszentrums: Geschlecht, Alter, Einkommen (Tausend Dollar), Ausgabenpunkte (1 bis 100)."""
    df = pd.read_csv(DATA / "Mall_Customers.csv").drop(columns="CustomerID")
    df.columns = ["gender", "age", "income", "score"]
    return df


def load_wine_data():
    """178 Weine mit 13 chemischen Messwerten, letzte Spalte: Gruppe 1, 2 oder 3."""
    return pd.read_csv(DATA / "Wine.csv").rename(columns={"Customer_Segment": "winery"})


def load_basket_data():
    """7501 Einkäufe als Mengen von Produkten."""
    with open(DATA / "Market_Basket_Optimisation.csv", encoding="utf-8", newline="") as file:
        return [frozenset(product.strip() for product in row if product.strip()) for row in csv.reader(file)]


def load_click_data():
    """10000 Nutzer (Zeilen), 10 Anzeigen (Spalten): 1 = würde klicken. Simulierte Daten."""
    return pd.read_csv(DATA / "Ads_CTR_Optimisation.csv")


def simulate_bandit(clicks, choose, rounds=10_000, runs=100, batch=1, seed=0):
    """Spielt eine Strategie in vielen Durchläufen durch, jedes Mal mit neu gemischten Nutzern.

    choose(shown, clicked, t, rng) bekommt Tabellen (Durchläufe x Anzeigen) und liefert je Durchlauf eine Anzeige.
    Mit batch > 1 erfährt die Strategie die Klicks erst am Ende jedes Blocks.
    Ergebnis: mittlerer aufsummierter Verlust je Runde, Einblendungen und Klicks je Durchlauf.
    """
    clicks, rng, every = np.asarray(clicks), np.random.default_rng(seed), np.arange(runs)
    rate = clicks.mean(axis=0)
    users = np.array([rng.permutation(len(clicks))[:rounds] for _ in range(runs)])
    shown, clicked = np.zeros((runs, clicks.shape[1])), np.zeros((runs, clicks.shape[1]))
    loss = np.empty(rounds)
    for t in range(rounds):
        if t % batch == 0:
            known_shown, known_clicked = shown.copy(), clicked.copy()
        ad = choose(known_shown, known_clicked, t, rng)
        shown[every, ad] += 1
        clicked[every, ad] += clicks[users[:, t], ad]
        loss[t] = (rate.max() - rate[ad]).mean()
    return loss.cumsum(), shown, clicked.sum(axis=1)


def split_classes(df, target, test_size=0.25, seed=0):
    """Wie split, hält aber den Anteil der Klassen in Training und Test gleich (Stratifizierung)."""
    return train_test_split(df.drop(columns=target), df[target], test_size=test_size,
                            random_state=seed, stratify=df[target])


def plot_regions(ax, model, X, y, labels=("Klasse 0", "Klasse 1")):
    """Färbt ein, was das Modell wo vorhersagt, und zeichnet die Daten darüber. Genau zwei Merkmale."""
    first, second = (np.linspace(X[c].min() - 0.05 * np.ptp(X[c]), X[c].max() + 0.05 * np.ptp(X[c]), 200)
                     for c in X.columns)
    a, b = np.meshgrid(first, second)
    region = model.predict(pd.DataFrame({X.columns[0]: a.ravel(), X.columns[1]: b.ravel()})).reshape(a.shape)
    ax.pcolormesh(a, b, region, cmap=ListedColormap([BLUE, ORANGE]), vmin=0, vmax=1, alpha=0.18, lw=0, rasterized=True)
    for value, color, marker in [(0, BLUE, "o"), (1, ORANGE, "^")]:
        chosen = np.asarray(y) == value
        ax.scatter(X.loc[chosen, X.columns[0]], X.loc[chosen, X.columns[1]], s=26, color=color, marker=marker,
                   edgecolor="white", linewidth=0.5, label=labels[value])
    ax.set(xlabel=X.columns[0], ylabel=X.columns[1])
    ax.grid(visible=False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncols=2)


def plot_clusters(ax, points, groups, names=None):
    """Zeichnet Gruppen mit Farbe und Form. Ohne names steht eine Nummer in der Mitte, mit names eine Legende dabei."""
    points, groups = np.asarray(points), np.asarray(groups)
    for i, group in enumerate(np.unique(groups)):
        chosen = points[groups == group]
        ax.scatter(chosen[:, 0], chosen[:, 1], s=30, color=[BLUE, ORANGE, AQUA, INK, MUTED][i % 5], marker="o^sDvPX"[i % 7],
                   edgecolor="white", linewidth=0.5, label=names[i] if names is not None else None)
        if names is None:
            middle = chosen[((chosen - chosen.mean(axis=0)) ** 2).sum(axis=1).argmin()]   # liegt immer in der Gruppe
            ax.text(*middle, str(i + 1), ha="center", va="center", color=INK, fontweight="bold", zorder=5,
                    bbox={"boxstyle": "circle", "facecolor": "white", "edgecolor": INK, "alpha": 0.9})
    if names is not None:
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncols=3)


def make_flat_data(n=500, seed=0):
    """Künstliche Wohnungen: Viertel, Fläche (m²), Baujahr und Miete (Euro). Jeder m² kostet in Wahrheit 10 Euro."""
    rng = np.random.default_rng(seed)
    extra = pd.Series({"Altstadt": 400, "Bahnhof": -100, "Neubau": 250, "Randlage": 0})
    district = rng.choice(extra.index, n, p=[0.2, 0.3, 0.2, 0.3])
    area, year = rng.normal(75, 20, n).clip(25, 150).round(), rng.integers(1950, 2025, n)
    rent = 100 + 10 * area + 2 * (year - 1950) + extra[district].to_numpy() + rng.normal(0, 80, n)
    return pd.DataFrame({"district": district, "area": area, "year": year, "rent": rent.round()})


def remove_values(df, column, share, cause=None, seed=0):
    """Löscht einen Anteil der Werte einer Spalte: rein zufällig oder bevorzugt dort, wo die Spalte cause groß ist."""
    rng, gaps = np.random.default_rng(seed), df.copy()
    weight = np.ones(len(df)) if cause is None else np.exp(1.5 * (df[cause] - df[cause].mean()) / df[cause].std())
    rows = rng.choice(len(df), round(share * len(df)), replace=False, p=np.asarray(weight / weight.sum()))
    gaps[column] = gaps[column].astype(float)
    gaps.loc[gaps.index[rows], column] = np.nan
    return gaps


def true_curve(x):
    """Die wahre Kurve hinter den künstlichen Daten."""
    return np.sin(2 * np.pi * np.asarray(x))


def make_curve(n=30, noise=0.3, seed=0):
    """Künstliche Daten mit bekannter Wahrheit: y = sin(2*pi*x) + Rauschen."""
    rng = np.random.default_rng(seed)
    x = np.sort(rng.uniform(0, 1, n))
    return x.reshape(-1, 1), true_curve(x) + rng.normal(0, noise, n)


def scores(y, y_hat):
    """R2 (höher ist besser) sowie RMSE und MAE (niedriger ist besser)."""
    return {"R2": r2_score(y, y_hat),
            "RMSE": root_mean_squared_error(y, y_hat),
            "MAE": mean_absolute_error(y, y_hat)}
