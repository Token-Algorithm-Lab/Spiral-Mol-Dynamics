import unittest

from benchmark_fcrn_equal_threads import cpu_set, utilization, replay_command, timers, completed_prefix


class EqualThreadTests(unittest.TestCase):
    def test_cpu_ranges(self):
        self.assertEqual(cpu_set('20-22,60'), {20, 21, 22, 60})
        for value in ('2-1', '2,,3', '-1', 'x'):
            with self.assertRaises(ValueError): cpu_set(value)

    def test_cpu_utilization(self):
        self.assertEqual(utilization({2: (100, 50)}, {2: (200, 130)}), {2: 20.0})
        with self.assertRaises(ValueError): utilization({2: (100, 50)}, {2: (100, 50)})

    def test_replay_changes_only_threads_and_output(self):
        original = ['gmx', 'mdrun', '-nsteps', '5000', '-resetstep', '500', '-ntmpi', '1',
                    '-ntomp', '4', '-nb', 'gpu', '-pme', 'gpu', '-bonded', 'gpu', '-update', 'gpu',
                    '-pin', 'off', '-nstlist', '20', '-deffnm', '/old/run', '-s', '/fixed.tpr']
        result = replay_command(original, '/new/run')
        self.assertEqual([(a, b) for a, b in zip(original, result) if a != b], [('4', '1'), ('/old/run', '/new/run')])
        original[original.index('-nsteps')+1] = '2000'
        with self.assertRaises(ValueError): replay_command(original, '/new/run')

    def test_activity_timers(self):
        names = ['Neighbor search', 'PME GPU mesh', 'Wait GPU state copy', 'Kinetic energy']
        text = '\n'.join(f' {name} 1 1 42 3.25 8.1 12.5' for name in names)
        result = timers(text)
        self.assertEqual(result['Neighbor search'], {'calls': 42, 'wall_seconds': 3.25})
        with self.assertRaises(ValueError): timers('')

    def test_resume_requires_ordered_incomplete_prefix(self):
        orders = [['stock', 'esp'], ['esp', 'stock']]
        rows = [{'pair': 0, 'variant': 'stock'}, {'pair': 0, 'variant': 'esp'}]
        self.assertEqual(completed_prefix({'rows': rows}, orders), {(0, 'stock'), (0, 'esp')})
        with self.assertRaises(ValueError): completed_prefix({'rows': rows[::-1]}, orders)
        full = rows + [{'pair': 1, 'variant': 'esp'}, {'pair': 1, 'variant': 'stock'}]
        with self.assertRaises(ValueError): completed_prefix({'rows': full}, orders)


if __name__ == '__main__':
    unittest.main()
