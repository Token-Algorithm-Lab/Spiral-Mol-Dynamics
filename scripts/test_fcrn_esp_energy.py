import unittest

from audit_fcrn_esp_energy import TERMS, electrostatic_energy, read_energy
from audit_fcrn_esp_virial import read_virial, tensor_difference


class EnergyAuditTests(unittest.TestCase):
    def sample(self, values=None):
        return '\n'.join([f'@ s{i} legend "{term}"' for i, term in enumerate(TERMS)]
                         + ['0 ' + ' '.join(map(str, values or range(1, 12)))])

    def test_terms_and_single_frame(self):
        parsed = read_energy(self.sample())
        self.assertEqual(parsed['terms_kj_mol']['Coul. recip.'], 10)
        with self.assertRaises(ValueError):
            read_energy(self.sample() + '\n' + '0 ' * 12)
        with self.assertRaises(ValueError):
            read_energy(self.sample().replace('Coul. recip.', 'Vir-XX'))

    def test_nonfinite_rejected(self):
        with self.assertRaises(ValueError):
            read_energy(self.sample([float('nan')] * 11))

    def test_charge_difference_and_closure(self):
        charged = read_energy(self.sample([0, 0, 0, 0, 3, 2, 5, 0, 6, 7, 23]))
        neutral = read_energy(self.sample([0, 0, 0, 0, 3, 0, 5, 0, 0, 0, 8]))
        result = electrostatic_energy(charged, neutral)
        self.assertEqual(result['electrostatic_kj_mol'], 15)
        self.assertEqual(result['potential_minus_coulomb_sum_kj_mol'], 0)
        self.assertTrue(all(x == 0 for x in result['non_electrostatic_differences_kj_mol'].values()))

    def test_debug_virial_complete_unique(self):
        text = '\n'.join(f'vir_force[{i:5d}]={{1.0e2, -2.0, 0.0}}' for i in range(3))
        tensor = read_virial(text)
        self.assertEqual(tensor[1], [100, -2, 0])
        self.assertEqual(tensor_difference(tensor, tensor)['relative_frobenius'], 0)
        with self.assertRaises(ValueError):
            read_virial(text + '\n' + text)
        with self.assertRaises(ValueError):
            read_virial(text.replace('vir_force[    2]', 'vir_part[    2]'))


if __name__ == '__main__':
    unittest.main()
