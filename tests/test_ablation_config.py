import unittest
from protect.run_ablation import variant_config, VARIANTS

class AblationConfigTests(unittest.TestCase):
    def test_full_defaults(self):
        self.assertEqual(variant_config({}, 'full')['ablation'], {})
    def test_independent_variants(self):
        for name in ('no_face_allocation','no_motion_scaling','no_visibility_loss'):
            self.assertEqual(list(variant_config({}, name)['ablation'].values()), [False])
    def test_no_mutation(self):
        base = {'optimization': {'max_steps': 120}}
        result = variant_config(base, 'full')
        result['optimization']['max_steps'] = 1
        self.assertEqual(base['optimization']['max_steps'], 120)
