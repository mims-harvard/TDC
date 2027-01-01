import numpy as np

from .multi_pred_dataset import DataLoader as DL
from ..dataset_configs.config_map import ConfigMap
from ..feature_generators.anndata_to_dataframe import AnnDataToDataFrame
from ..utils import create_fold, create_fold_setting_cold, create_combination_split


def _obs_with_pos(obs):
    """Copy an AnnData obs frame with a unique index and positional pointer."""
    pos_col = "_tdc_adata_pos"
    while pos_col in obs.columns:
        pos_col = f"_{pos_col}"
    # Reset the copy's index so index-based split helpers do not drop rows when
    # adata.obs_names contains duplicates.
    obs_copy = obs.reset_index(drop=True).copy()
    obs_copy[pos_col] = np.arange(len(obs_copy))
    return obs_copy, pos_col


class DataLoader(DL):

    def __init__(self,
                 name,
                 path,
                 print_stats=False,
                 dataset_names=None,
                 no_convert=True):
        super(DataLoader, self).__init__(name, path, print_stats, dataset_names)
        self.adata = self.df  # this is in AnnData format
        if no_convert:
            return
        cmap = ConfigMap()
        self.cmap = cmap
        self.config = cmap.get(name)
        if self.config is None:
            # default to converting adata to dataframe as is
            self.df = AnnDataToDataFrame.anndata_to_df(self.adata)
        else:
            cf = self.config()
            self.df = cf.processing_callback(self.adata)

    def get_adata(self):
        """Return the underlying dataset in AnnData format."""
        return self.adata

    def get_data(self, format="df"):
        """Return the dataset in the requested format.

        Args:
            format (str, optional): Output format ('df', 'dict', 'anndata', or
                'adata'). Defaults to 'df'.

        Returns:
            pandas.DataFrame/dict/anndata.AnnData: Dataset in the requested
                format.
        """
        if format in ("anndata", "adata"):
            return self.get_adata()
        return super().get_data(format=format)

    def get_split(self,
                  method="random",
                  seed=42,
                  frac=[0.7, 0.1, 0.2],
                  column_name=None,
                  data_ready=False,
                  use_anndata=False):
        """Split dataset into train/valid/test partitions.

        Args:
            method (str, optional): Split method ('random', 'cold_split', or
                'combination'). Defaults to 'random'.
            seed (int, optional): Random seed. Defaults to 42.
            frac (list, optional): Train/valid/test fractions. Defaults to
                [0.7, 0.1, 0.2].
            column_name (str or list, optional): Column name(s) in ``df`` (or
                ``adata.obs`` when ``use_anndata=True``) for ``cold_split``.
            data_ready (bool, optional): Whether ``self.df`` is already ready
                for splitting. Defaults to False.
            use_anndata (bool, optional): If True, split ``self.adata`` by
                ``obs`` and return a dict of AnnData objects. Defaults to False.

        Returns:
            dict: Dictionary with keys ('train', 'valid', 'test') mapping to
                DataFrame or AnnData partitions.
        """
        if not use_anndata:
            return super().get_split(method=method,
                                     seed=seed,
                                     frac=frac,
                                     column_name=column_name,
                                     data_ready=data_ready)

        obs, pos_col = _obs_with_pos(self.adata.obs)

        if method == "random":
            splits = create_fold(obs, seed, frac)
        elif method == "cold_split":
            if isinstance(column_name, str):
                column_name = [column_name]
            if (column_name is None) or (not all(
                [x in self.adata.obs.columns.values for x in column_name])):
                raise AttributeError(
                    "For cold_split, please provide one or multiple column names that are contained in adata.obs."
                )
            splits = create_fold_setting_cold(obs, seed, frac, column_name)
        elif method == "combination":
            splits = create_combination_split(obs, seed, frac)
        else:
            raise AttributeError(
                "Please select a splitting strategy from random, cold_split, or combination."
            )

        return {
            split_name: self.adata[split_df[pos_col].to_numpy()]
            for split_name, split_df in splits.items()
        }

