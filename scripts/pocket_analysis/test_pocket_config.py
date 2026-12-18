import unittest
from pathlib import Path

from derive_ligand_pocket_config import derive_residues, parse_pdb_heavy_atoms, parse_sdf_atoms
from make_gromacs_index import build_groups, parse_moleculetype_atoms
from pocket_config import default_residue_label, load_config, validate_config


class GenericPocketConfigTests(unittest.TestCase):
    def test_default_label_has_no_fcrn_assumption(self):
        self.assertEqual(default_residue_label("KinaseA", "ASP", 150), "KinaseA_D150")
        self.assertEqual(default_residue_label("chain B", "MSE", "12"), "chain_B_M12")

    def test_config_rejects_unknown_anchor(self):
        config = {
            "schema_version": "spiral-md.pocket-analysis.v1",
            "system_id": "toy",
            "molecules": [{"name": "Protein_chain_A", "role": "Protein"}],
            "pocket": {
                "residues": [{"molecule": "Protein_chain_A", "resnr": 1, "resname": "ALA", "label": "A1"}],
                "anchor_pairs": [{"name": "bad", "a": "A1", "b": "missing"}],
            },
        }
        with self.assertRaises(ValueError):
            validate_config(config)

    def test_build_groups_from_minimal_topology(self):
        top_text = """
[ moleculetype ]
; Name            nrexcl
Protein_chain_A  3

[ atoms ]
; nr type resnr residue atom cgnr charge mass
1  C  1 ALA N   1 0.0 14.0
2  H  1 ALA H   1 0.0 1.0
3  C  1 ALA CA  1 0.0 12.0
4  C  2 ASP N   2 0.0 14.0

[ moleculetype ]
; Name            nrexcl
Protein_chain_B  3

[ atoms ]
1  C  5 GLY N   1 0.0 14.0
2  H  5 GLY H   1 0.0 1.0
3  C  5 GLY CA  1 0.0 12.0
"""
        tmp = Path("tmp") / "pocket-analysis-tests"
        tmp.mkdir(parents=True, exist_ok=True)
        top = tmp / "toy.top"
        top.write_text(top_text)
        molecules = parse_moleculetype_atoms(top)
        config = {
            "schema_version": "spiral-md.pocket-analysis.v1",
            "system_id": "toy",
            "molecules": [
                {"name": "Protein_chain_A", "role": "A"},
                {"name": "Protein_chain_B", "role": "B"},
            ],
            "pocket": {
                "residues": [
                    {"molecule": "Protein_chain_A", "resnr": 1, "resname": "ALA", "label": "A_A1"},
                    {"molecule": "Protein_chain_B", "resnr": 5, "resname": "GLY", "label": "B_G5"},
                ],
                "anchor_pairs": [{"name": "open", "a": "A_A1", "b": "B_G5"}],
            },
        }
        groups, diagnostics = build_groups(config, molecules)
        self.assertEqual(groups["A_A1"], [1, 3])
        self.assertEqual(groups["B_G5"], [5, 7])
        self.assertEqual(diagnostics["groups"]["pocket_heavy"], 4)

    def test_derive_static_ligand_pocket_from_pdb_and_sdf(self):
        tmp = Path("tmp") / "pocket-analysis-tests"
        tmp.mkdir(parents=True, exist_ok=True)
        pdb = tmp / "static.pdb"
        sdf = tmp / "ligand.sdf"
        pdb.write_text(
            "\n".join(
                [
                    "ATOM      1  CA  ALA A  10       0.000   0.000   0.000  1.00  0.00           C",
                    "ATOM      2  CB  ALA A  10       0.500   0.000   0.000  1.00  0.00           C",
                    "ATOM      3  CA  ASP B  20       3.000   0.000   0.000  1.00  0.00           C",
                    "ATOM      4  CA  GLY B  21      10.000   0.000   0.000  1.00  0.00           C",
                ]
            )
            + "\n",
            encoding="utf-8",
        )
        sdf.write_text(
            "\n".join(
                [
                    "ligand",
                    "test",
                    "",
                    "  2  0  0  0  0  0            999 V2000",
                    "    0.1000    0.0000    0.0000 C   0  0  0  0  0  0  0  0  0  0  0  0",
                    "    9.9000    0.0000    0.0000 H   0  0  0  0  0  0  0  0  0  0  0  0",
                    "M  END",
                    "$$$$",
                ]
            )
            + "\n",
            encoding="utf-8",
        )
        ligand_atoms = parse_sdf_atoms(sdf)
        residues = derive_residues(parse_pdb_heavy_atoms(pdb), ligand_atoms, 3.5)
        self.assertEqual([row["label"] for row in residues], ["A_A10", "B_D20"])
        self.assertEqual(residues[0]["molecule"], "chain_A")


if __name__ == "__main__":
    unittest.main()
