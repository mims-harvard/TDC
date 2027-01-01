# -*- coding: utf-8 -*-

import os
import sys
import unittest

import anndata as ad
import numpy as np
import pandas as pd

# temporary solution for relative imports in case TDC is not installed
sys.path.append(
    os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from tdc.multi_pred.anndata_dataset import DataLoader as AnnDataLoader
from tdc.multi_pred.perturboutcome import PerturbOutcome


def _make_adata(duplicate_obs_names=False):
    n_obs = 40
    n_vars = 4
    x = np.arange(n_obs * n_vars, dtype=np.float32).reshape(n_obs, n_vars)
    cell_lines = ["A"] * 20 + ["B"] * 20
    perts = (["control"] * 4 + ["d1"] * 4 + ["d2"] * 4 + ["d3"] * 4 +
             ["d4"] * 4) * 2
    obs_names = [f"dup_{i % 5}" for i in range(n_obs)] if duplicate_obs_names \
        else [f"cell_{i}" for i in range(n_obs)]
    obs = pd.DataFrame(
        {
            "cell_id": np.arange(n_obs),
            "cell_line": cell_lines,
            "perturbation": perts,
        },
        index=obs_names,
    )
    var = pd.DataFrame({"gene_symbol": [f"G{i}" for i in range(n_vars)]},
                       index=[f"gene_{i}" for i in range(n_vars)])
    return ad.AnnData(X=x, obs=obs, var=var)


def _make_anndata_loader(adata, df=None):
    loader = object.__new__(AnnDataLoader)
    loader.name = "synthetic_anndata"
    loader.path = "./data"
    loader.adata = adata
    loader.df = adata if df is None else df
    return loader


def _make_perturb_loader(adata, is_gene=False, is_combo=False):
    loader = object.__new__(PerturbOutcome)
    loader.name = "synthetic_perturb"
    loader.path = "./data"
    loader.adata = adata
    loader.df = adata
    loader.is_gene = is_gene
    loader.is_combo = is_combo
    return loader


class TestAnnDataDataset(unittest.TestCase):

    def test_get_adata_and_get_data_formats(self):
        adata = _make_adata()
        df = pd.DataFrame({"gene_0": [0.0, 1.0]})

        loader_raw = _make_anndata_loader(adata)
        self.assertIs(loader_raw.get_adata(), adata)
        self.assertIs(loader_raw.get_data(format="anndata"), adata)
        self.assertIs(loader_raw.get_data(format="adata"), adata)
        self.assertIs(loader_raw.get_data(format="df"), adata)

        loader_converted = _make_anndata_loader(adata, df=df)
        self.assertIs(loader_converted.get_adata(), adata)
        self.assertIs(loader_converted.get_data(format="anndata"), adata)
        self.assertIs(loader_converted.get_data(format="adata"), adata)
        self.assertIs(loader_converted.get_data(format="df"), df)

        with self.assertRaises(AttributeError):
            loader_converted.get_data(format="invalid")

    def test_get_split_random_use_anndata_preserves_data_and_handles_duplicates(
            self):
        adata = _make_adata(duplicate_obs_names=True)
        adata.obs["_tdc_adata_pos"] = "existing"
        orig_cols = list(adata.obs.columns)
        loader = _make_anndata_loader(adata)

        splits = loader.get_split(method="random",
                                  seed=42,
                                  frac=[0.6, 0.2, 0.2],
                                  use_anndata=True)

        self.assertEqual(set(splits.keys()), {"train", "valid", "test"})
        seen_ids = []
        for part in splits.values():
            self.assertIsInstance(part, ad.AnnData)
            self.assertEqual(part.n_vars, adata.n_vars)
            self.assertEqual(list(part.var["gene_symbol"]),
                             list(adata.var["gene_symbol"]))
            self.assertEqual(list(part.obs.columns), orig_cols)
            for row_idx, cell_id in enumerate(part.obs["cell_id"].to_numpy()):
                np.testing.assert_array_equal(part.X[row_idx], adata.X[cell_id])
                seen_ids.append(cell_id)

        self.assertEqual(sorted(seen_ids), list(range(adata.n_obs)))
        self.assertEqual(list(adata.obs.columns), orig_cols)

    def test_get_split_cold_split_use_anndata(self):
        n_obs = 50
        obs = pd.DataFrame(
            {
                "cell_line": [f"CL{i % 5}" for i in range(n_obs)],
                "cell_id": np.arange(n_obs),
            },
            index=[f"cell_{i}" for i in range(n_obs)],
        )
        adata = ad.AnnData(X=np.eye(n_obs, 3, dtype=np.float32), obs=obs)
        loader = _make_anndata_loader(adata)

        splits = loader.get_split(method="cold_split",
                                  seed=42,
                                  frac=[0.6, 0.2, 0.2],
                                  column_name="cell_line",
                                  use_anndata=True)

        train_cl = set(splits["train"].obs["cell_line"])
        val_cl = set(splits["valid"].obs["cell_line"])
        test_cl = set(splits["test"].obs["cell_line"])
        self.assertEqual(len(train_cl & val_cl), 0)
        self.assertEqual(len(train_cl & test_cl), 0)
        self.assertEqual(len(val_cl & test_cl), 0)
        for part in splits.values():
            self.assertIsInstance(part, ad.AnnData)

        with self.assertRaises(AttributeError):
            loader.get_split(method="cold_split",
                             column_name="missing_col",
                             use_anndata=True)

    def test_perturboutcome_cellline_split_pandas_and_anndata(self):
        adata = _make_adata()
        loader = _make_perturb_loader(adata)

        df_splits = loader.get_cellline_split(ratios=[0.6, 0.2, 0.2],
                                              random_state=42,
                                              split_to_unseen=False,
                                              remove_unseen=True)
        ad_splits = loader.get_cellline_split(ratios=[0.6, 0.2, 0.2],
                                              random_state=42,
                                              split_to_unseen=False,
                                              remove_unseen=True,
                                              use_anndata=True)

        self.assertEqual(set(df_splits.keys()), {"A", "B"})
        self.assertEqual(set(ad_splits.keys()), {"A", "B"})
        for cl in ("A", "B"):
            self.assertEqual(ad_splits[cl]["adj"], df_splits[cl]["adj"])
            for key in ("control", "train", "dev", "test"):
                self.assertIsInstance(df_splits[cl][key], pd.DataFrame)
                self.assertIsInstance(ad_splits[cl][key], ad.AnnData)
                self.assertEqual(ad_splits[cl][key].n_vars, adata.n_vars)
                np.testing.assert_array_equal(
                    ad_splits[cl][key].obs["cell_id"].to_numpy(),
                    df_splits[cl][key]["cell_id"].to_numpy(),
                )
                np.testing.assert_array_equal(
                    ad_splits[cl][key].X,
                    adata.X[df_splits[cl][key]["cell_id"].to_numpy()],
                )

    def test_perturboutcome_cellline_split_unseen_anndata(self):
        adata = _make_adata()
        loader = _make_perturb_loader(adata)

        ad_splits = loader.get_cellline_split(ratios=[0.5, 0.25, 0.25],
                                              random_state=42,
                                              split_to_unseen=True,
                                              use_anndata=True)

        for cl in ("A", "B"):
            self.assertEqual(set(ad_splits[cl].keys()),
                             {"control", "train", "dev", "test"})
            train_p = set(ad_splits[cl]["train"].obs["perturbation"])
            dev_p = set(ad_splits[cl]["dev"].obs["perturbation"])
            test_p = set(ad_splits[cl]["test"].obs["perturbation"])
            self.assertEqual(len(train_p & dev_p), 0)
            self.assertEqual(len(train_p & test_p), 0)
            self.assertEqual(len(dev_p & test_p), 0)
            for key in ("control", "train", "dev", "test"):
                self.assertIsInstance(ad_splits[cl][key], ad.AnnData)

    def test_perturboutcome_get_split_defaults_and_anndata_and_random(self):
        adata = _make_adata()
        loader = _make_perturb_loader(adata)

        default_splits = loader.get_split(ratios=[0.6, 0.2, 0.2])
        self.assertIsInstance(default_splits["A"]["train"], pd.DataFrame)

        ad_cell_splits = loader.get_split(ratios=[0.6, 0.2, 0.2],
                                          use_anndata=True)
        self.assertIsInstance(ad_cell_splits["A"]["train"], ad.AnnData)
        self.assertIsInstance(ad_cell_splits["B"]["test"], ad.AnnData)

        random_splits = loader.get_split(ratios=[0.6, 0.2, 0.2],
                                         use_random=True,
                                         random_state=42,
                                         use_anndata=True)
        self.assertEqual(set(random_splits.keys()),
                         {"control", "train", "dev", "test"})
        total = 0
        for key in ("control", "train", "dev", "test"):
            self.assertIsInstance(random_splits[key], ad.AnnData)
            total += random_splits[key].n_obs
        self.assertEqual(total, adata.n_obs)
        self.assertEqual(
            set(random_splits["control"].obs["perturbation"].unique()),
            {"control"},
        )
        self.assertNotIn("control",
                         set(random_splits["train"].obs["perturbation"]))
        self.assertNotIn("control",
                         set(random_splits["dev"].obs["perturbation"]))
        self.assertNotIn("control",
                         set(random_splits["test"].obs["perturbation"]))


if __name__ == "__main__":
    unittest.main()
