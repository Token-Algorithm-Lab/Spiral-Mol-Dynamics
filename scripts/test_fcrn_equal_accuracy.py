import unittest

from benchmark_fcrn_equal_accuracy import performance


class EqualAccuracyBenchmarkTests(unittest.TestCase):
    def test_wall_is_second_time_column(self):
        result = performance('Time: 400.0 100.0 400.0\nPerformance: 7.777 3.086\n')
        self.assertEqual(result['gromacs_wall_seconds'], 100.0)
        self.assertEqual(result['gromacs_core_seconds'], 400.0)
        self.assertEqual(result['ns_day'], 7.777)

    def test_missing_or_invalid_timers_rejected(self):
        for text in ('Performance: 1.0', 'Time: 1.0 2.0',
                     'Time: 0.0 2.0\nPerformance: 1.0',
                     'Time: 1.0 2.0\nPerformance: nan'):
            with self.assertRaises(ValueError):
                performance(text)


if __name__ == '__main__':
    unittest.main()
