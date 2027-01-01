import numpy as np
import pytest

import lernlabor as ll


def test_diabetes_has_target_and_no_gaps():
    df = ll.load_diabetes_data()
    assert df.shape == (442, 11)
    assert df.columns[-1] == ll.TARGET
    assert not df.isna().any().any()


def test_split_is_reproducible():
    df = ll.load_diabetes_data()
    a, b = ll.split(df), ll.split(df)
    for left, right in zip(a, b):
        assert left.equals(right)
    assert len(a[0]) == 353 and len(a[1]) == 89
    assert ll.TARGET not in a[0].columns


def test_split_can_select_features():
    X_train, *_ = ll.split(ll.load_diabetes_data(), ["bmi"])
    assert list(X_train.columns) == ["bmi"]


def test_curve_without_noise_is_the_truth():
    X, y = ll.make_curve(n=12, noise=0, seed=3)
    assert X.shape == (12, 1)
    assert np.allclose(y, ll.true_curve(X[:, 0]))


def test_scores_known_values():
    result = ll.scores([1, 2, 3], [1, 2, 5])
    assert result["R2"] == pytest.approx(-1)
    assert result["RMSE"] == pytest.approx(np.sqrt(4 / 3))
    assert result["MAE"] == pytest.approx(2 / 3)


def test_ads_data():
    df = ll.load_ads_data()
    assert list(df.columns) == ["age", "salary", "purchased"]
    assert df["purchased"].value_counts().to_dict() == {0: 257, 1: 143}


def test_tumor_data_marks_malignant_as_one():
    df = ll.load_tumor_data()
    assert df.shape == (569, 31)
    assert df["malignant"].sum() == 212


def test_split_classes_keeps_shares():
    X_train, X_test, y_train, y_test = ll.split_classes(ll.load_ads_data(), "purchased")
    assert list(X_train.columns) == ["age", "salary"]
    assert len(X_test) == 100
    assert y_train.mean() == pytest.approx(y_test.mean(), abs=0.01)


def test_plot_regions_draws_both_classes():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.linear_model import LogisticRegression
    X, _, y, _ = ll.split_classes(ll.load_ads_data(), "purchased")
    fig, ax = plt.subplots()
    ll.plot_regions(ax, LogisticRegression().fit(X, y), X, y, ("nein", "ja"))
    assert [t.get_text() for t in ax.get_legend().get_texts()] == ["nein", "ja"]
    assert ax.get_xlabel() == "age"
    plt.close(fig)


def test_cell_data_has_no_patient_number():
    df = ll.load_cell_data()
    assert df.shape == (683, 10)
    assert "Sample code number" not in df.columns
    assert df.columns[-1] == "malignant" and df["malignant"].sum() == 239


def test_mall_data_has_no_customer_number():
    df = ll.load_mall_data()
    assert list(df.columns) == ["gender", "age", "income", "score"]
    assert len(df) == 200 and df["income"].max() == 137


def test_wine_data():
    df = ll.load_wine_data()
    assert df.shape == (178, 14)
    assert df["winery"].value_counts().to_dict() == {2: 71, 1: 59, 3: 48}


def test_plot_clusters_numbers_or_names_the_groups():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    points, groups = np.array([[0, 0], [1, 1], [5, 5], [6, 6]]), np.array([0, 0, 1, 1])
    fig, (numbered, named) = plt.subplots(1, 2)
    ll.plot_clusters(numbered, points, groups)
    assert [t.get_text() for t in numbered.texts] == ["1", "2"] and numbered.get_legend() is None
    ll.plot_clusters(named, points, groups, names=["A", "B"])
    assert [t.get_text() for t in named.get_legend().get_texts()] == ["A", "B"]
    plt.close(fig)


def test_basket_data_is_clean():
    baskets = ll.load_basket_data()
    products = frozenset().union(*baskets)
    assert len(baskets) == 7501 and len(products) == 119
    assert "nan" not in products and "" not in products
    assert all(p == p.strip() for p in products)


def test_click_data():
    clicks = ll.load_click_data()
    assert clicks.shape == (10000, 10)
    assert clicks["Ad 5"].sum() == 2695


def test_simulation_of_the_best_ad_has_no_regret():
    clicks = ll.load_click_data()
    regret, shown, total = ll.simulate_bandit(clicks, lambda n, s, t, rng: np.full(len(n), 4), runs=3)
    assert np.allclose(regret, 0) and regret.shape == (10000,)
    assert (shown[:, 4] == 10000).all() and (total == 2695).all()


def test_simulation_reports_back_only_after_each_batch():
    seen = []

    def watch(n, s, t, rng):
        seen.append(int(n.sum()))
        return np.zeros(len(n), dtype=int)

    ll.simulate_bandit(ll.load_click_data(), watch, rounds=6, runs=1, batch=3)
    assert seen == [0, 0, 0, 3, 3, 3]


def test_flats_are_complete_and_repeatable():
    flats = ll.make_flat_data(seed=1)
    assert list(flats.columns) == ["district", "area", "year", "rent"]
    assert len(flats) == 500 and flats.notna().all().all()
    assert flats.equals(ll.make_flat_data(seed=1))


def test_remove_values_leaves_gaps_only_where_asked():
    flats = ll.make_flat_data()
    gaps = ll.remove_values(flats, "area", 0.3)
    assert gaps["area"].isna().sum() == 150
    assert gaps.drop(columns="area").equals(flats.drop(columns="area"))
    assert flats["area"].notna().all()                       # das Original bleibt unberührt


def test_remove_values_can_depend_on_a_column():
    flats = ll.make_flat_data()
    missing = ll.remove_values(flats, "area", 0.3, cause="rent")["area"].isna()
    assert flats.loc[missing, "rent"].mean() > flats.loc[~missing, "rent"].mean() + 200
