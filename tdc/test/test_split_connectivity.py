# -*- coding: utf-8 -*-

from __future__ import division
from __future__ import print_function

import os
import sys

import unittest

import pandas as pd

# temporary solution for relative imports in case TDC is not installed
# if TDC is installed, no need to use the following line
sys.path.append(
    os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from tdc.utils.split import _connectivity_key, create_scaffold_split

# the prazosin pair reported in https://github.com/mims-harvard/TDC/issues/407:
# two protomers of one drug, identical InChIKey connectivity block
# (IENZQIKPVFGBNW), different Murcko scaffolds
PRAZOSIN_AMINE = "COc1cc2nc(N3CCN(C(=O)c4ccco4)CC3)nc(N)c2cc1OC"
PRAZOSIN_IMINE = "COc1cc2[nH]c(N3CCN(C(=O)c4ccco4)CC3)nc(=N)c2cc1OC"

# a free base and its salt, which differ only by the counter-ion
DEBRISOQUINE = "N=C1NCc2ccccc2N1"
DEBRISOQUINE_HEMISULFATE = "N=C1NCc2ccccc2N1.OS(=O)(=O)O"

# unrelated fillers, so that the split has other scaffolds to place
FILLERS = [
    "CC(=O)Oc1ccccc1C(=O)O",
    "CN1C=NC2=C1C(=O)N(C)C(=O)N2C",
    "CC(C)Cc1ccc(C(C)C(=O)O)cc1",
    "c1ccc2[nH]ccc2c1",
    "CCN(CC)CCNC(=O)c1ccc(N)cc1",
    "Clc1ccccc1Cl",
    "CC1=CC(=O)CC(C)(C)C1",
    "OCC1OC(O)C(O)C(O)C1O",
    "c1ccc(-c2ccccc2)cc1",
    "CCOC(=O)c1ccccc1",
    "NC(=O)c1ccncc1",
    "CSCCC(N)C(=O)O",
]


def _as_df(smiles_list):
    return pd.DataFrame({
        "Drug_ID": ["d%d" % i for i in range(len(smiles_list))],
        "Drug": smiles_list,
        "Y": [0.0] * len(smiles_list),
    })


def _split_of(split, smiles):
    """return the names of the splits a SMILES string ended up in"""
    return set(
        name for name, part in split.items() if smiles in set(part["Drug"]))


class TestScaffoldSplitConnectivity(unittest.TestCase):
    """create_scaffold_split must not put two forms of one molecule on
    opposite sides of the split (issue #407)"""

    def setUp(self):
        try:
            from rdkit import Chem  # noqa: F401
        except ImportError:
            self.skipTest("RDKit is not installed")

    def test_tautomers_stay_together(self):
        df = _as_df([PRAZOSIN_AMINE] + FILLERS + [PRAZOSIN_IMINE])
        split = create_scaffold_split(df,
                                      seed=42,
                                      frac=[0.5, 0.2, 0.3],
                                      entity="Drug")
        amine = _split_of(split, PRAZOSIN_AMINE)
        imine = _split_of(split, PRAZOSIN_IMINE)
        self.assertEqual(1, len(amine))
        self.assertEqual(amine, imine)

    def test_salt_and_free_base_stay_together(self):
        df = _as_df([DEBRISOQUINE] + FILLERS + [DEBRISOQUINE_HEMISULFATE])
        split = create_scaffold_split(df,
                                      seed=42,
                                      frac=[0.5, 0.2, 0.3],
                                      entity="Drug")
        base = _split_of(split, DEBRISOQUINE)
        salt = _split_of(split, DEBRISOQUINE_HEMISULFATE)
        self.assertEqual(1, len(base))
        self.assertEqual(base, salt)

    def test_distinct_molecules_are_not_merged(self):
        """merging must be driven by connectivity, not by sharing a split"""
        df = _as_df(FILLERS)
        grouped = create_scaffold_split(df,
                                        seed=42,
                                        frac=[0.5, 0.2, 0.3],
                                        entity="Drug",
                                        group_by_connectivity=True)
        legacy = create_scaffold_split(df,
                                       seed=42,
                                       frac=[0.5, 0.2, 0.3],
                                       entity="Drug",
                                       group_by_connectivity=False)
        for name in ["train", "valid", "test"]:
            self.assertEqual(legacy[name]["Drug"].tolist(),
                             grouped[name]["Drug"].tolist())

    def test_every_row_is_kept_once(self):
        smiles = [PRAZOSIN_AMINE] + FILLERS + [PRAZOSIN_IMINE]
        df = _as_df(smiles)
        split = create_scaffold_split(df,
                                      seed=42,
                                      frac=[0.5, 0.2, 0.3],
                                      entity="Drug")
        ids = sum([split[name]["Drug_ID"].tolist() for name in split], [])
        self.assertEqual(sorted(df["Drug_ID"].tolist()), sorted(ids))

    def test_the_pair_is_one_molecule_with_two_scaffolds(self):
        """the premise of the bug: same molecule, different Murcko scaffold"""
        from rdkit import Chem
        from rdkit.Chem.Scaffolds import MurckoScaffold

        scaffolds = [
            MurckoScaffold.MurckoScaffoldSmiles(mol=Chem.MolFromSmiles(smi),
                                                includeChirality=False)
            for smi in [PRAZOSIN_AMINE, PRAZOSIN_IMINE]
        ]
        self.assertNotEqual(scaffolds[0], scaffolds[1])
        self.assertEqual(_connectivity_key(PRAZOSIN_AMINE, Chem),
                         _connectivity_key(PRAZOSIN_IMINE, Chem))
        self.assertEqual(_connectivity_key(DEBRISOQUINE, Chem),
                         _connectivity_key(DEBRISOQUINE_HEMISULFATE, Chem))

    def test_unparsable_smiles_has_no_key(self):
        from rdkit import Chem

        self.assertIsNone(_connectivity_key("not a molecule", Chem))

    def tearDown(self):
        pass


if __name__ == "__main__":
    unittest.main()
