"""Focused tests for atom grouping, force metrics and frozen cavity mapping."""
from pathlib import Path
import unittest
from unittest.mock import Mock

from extract_fcrn_residue_sets import parse_mmcif
from analyze_fcrn_force_gate import cavity_mapping
from validate_fcrn_esp_force_gate import groups_for, compare
from repair_fcrn_chargeoff_gate import differences


ROOT = Path(__file__).resolve().parents[1]
CIF = ROOT / 'data/fcrn/structures/6C97.cif'
SELECTION = ROOT / 'data/fcrn/residue_sets/ucb_cavity_residues.json'


class ForceGateTests(unittest.TestCase):
    def test_groups_preserve_chains_and_hydrogens(self):
        atoms = [{'molecule_type': m, 'atom_name': n} for m, n in
                 [('Protein_chain_A', 'CA'), ('Protein_chain_A', '1H'),
                  ('Protein_chain_B', 'N'), ('SOL', 'OW'), ('NA', 'NA')]]
        groups = groups_for(atoms)
        self.assertEqual(groups['protein'], [0, 1, 2])
        self.assertEqual(groups['protein_heavy'], [0, 2])
        self.assertEqual(groups['Protein_chain_B'], [2])
        with self.assertRaises(ValueError):
            groups_for(atoms + [{'molecule_type': 'UNEXPECTED', 'atom_name': 'C'}])

    def test_metrics_and_length_guard(self):
        atoms = [{'atom_index_1based': 1}, {'atom_index_1based': 2}]
        result = compare([2, 0, 0, 0, 1, 0], [1, 0, 0, 0, 1, 0], atoms, {'all': [0, 1]})
        self.assertAlmostEqual(result['groups']['all']['relative_l2'], 2**-0.5)
        self.assertEqual(result['largest_20_atoms'][0]['atom_index_1based'], 1)
        with self.assertRaises(ValueError):
            compare([1], [1, 2], atoms, {'all': [0, 1]})

    def test_cavity_full_sequence_mapping_and_rejection(self):
        atoms = []
        for row in parse_mmcif(CIF)['_pdbx_poly_seq_scheme']:
            prefix = '_pdbx_poly_seq_scheme.'
            chain = row[prefix + 'asym_id']
            if chain in ('A', 'B'):
                atoms.append({'molecule_type': 'Protein_chain_' + chain,
                              'residue_number': int(row[prefix + 'seq_id']),
                              'residue_name': row[prefix + 'mon_id']})
        selected, mapping = cavity_mapping(atoms, CIF, SELECTION)
        self.assertEqual(len(selected), 22)
        self.assertEqual(len(mapping), 22)
        self.assertEqual({key.split('/')[0] for key in mapping}, {'Protein_chain_A', 'Protein_chain_B'})
        atoms[0]['residue_name'] = 'WRONG'
        with self.assertRaises(ValueError):
            cavity_mapping(atoms, CIF, SELECTION)

    def test_tpr_difference_capture(self):
        path = Mock(spec=Path)
        path.read_text.return_value = ('comparing atoms\natom.q[ 0] (1.000000e+00 - 0.000000e+00)\n'
                                       'InteractionList entry[1] (5 - 1)\n')
        parsed = differences(path)
        self.assertEqual(len(parsed), 2)
        self.assertTrue(parsed[1].startswith('InteractionList entry'))


if __name__ == '__main__':
    unittest.main()
