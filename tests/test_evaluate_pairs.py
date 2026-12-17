import tempfile
import unittest
from pathlib import Path
from eval.evaluate_pairs import discover, score, summarize

class TestPairs(unittest.TestCase):
    def test_matching(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            (root/'test_001_original_musetalk.mp4').touch()
            with self.assertRaises(ValueError): discover(root)
            (root/'test_001_protected_musetalk.mp4').touch()
            self.assertEqual(list(discover(root)),['test_001'])
    def test_scores(self):
        self.assertEqual(score({'mean_fake_score':1e-12}),1e-12)
        with self.assertRaises(ValueError): score({'mean_fake_score':float('nan')})
    def test_summary(self):
        rows=[dict(detector='npr',status='ok',original_score=.1,protected_score=.2),
              dict(detector='npr',status='ok',original_score=.3,protected_score=.1),
              dict(detector='npr',status='error')]
        s=summarize(rows)[0]
        self.assertEqual((s['pairs'],s['failed_pairs'],s['increased'],s['decreased']),(2,1,1,1))
        self.assertAlmostEqual(s['mean_change'],-.05)
if __name__=='__main__': unittest.main()
