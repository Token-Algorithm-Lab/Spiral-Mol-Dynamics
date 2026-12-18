"""Unit checks for the charge-off diagnostic, independent of GROMACS."""
import math
import unittest

from diagnose_cpu_esp_water import metrics, subtract, zero_charges


class DiagnosticTests(unittest.TestCase):
    def test_charge_only_edit(self):
        top = ('[ atoms ]\n1 OW 1 SOL OW 1 -0.834 16\n'
               '2 HW 1 SOL HW1 1 0.417 1\n3 HW 1 SOL HW2 1 0.417 1\n'
               '[ exclusions ]\n1 2 3\n')
        modified = zero_charges(top)
        self.assertIn('1 OW 1 SOL OW 1 0.0 16', modified)
        self.assertIn('[ exclusions ]\n1 2 3', modified)
        self.assertNotIn('0.417', modified)

    def test_unknown_atom_format_rejected(self):
        with self.assertRaises(ValueError):
            zero_charges('[ atoms ]\n1 OW 1 SOL OW 1 -0.834\n')

    def test_shapes(self):
        with self.assertRaises(ValueError):
            subtract([1], [1, 2])

    def test_metric_units(self):
        result = metrics([2, 0, 0], [1, 0, 0])
        self.assertEqual(result['relative_l2'], 1)
        self.assertEqual(result['max_atom_norm_kj_mol_nm'], 1)
        self.assertAlmostEqual(result['rms_component_kj_mol_nm'], 1/math.sqrt(3))


if __name__ == '__main__':
    unittest.main()
