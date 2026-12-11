"""Evaluator regressions and a live OpenCV inference-before-truth ordering test."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from benchmarks.experiments import study
from vision.calibration import HAVE_CV2


def record():
    return {'cell_id': 'cell-000001', 'decision': 'inconclusive',
        'predictions': {m: dict(zip(study.QUANTITIES, values)) for m, values in (
            ('nominal_prior', (46., 80., 0.)), ('hull_aabb', (47., 81., None)),
            ('ray_metrology', (46.1, None, None)))},
        'uncertainty_mm': dict(zip(study.QUANTITIES, (.2, None, None)))}


class EvaluatorTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.addCleanup(self.temp.cleanup)
        path = self.root / 'truth/cells'
        path.mkdir(parents=True)
        (path / 'cell-000001.json').write_text(json.dumps({
            'diameter_mm': 46.3, 'height_mm': 80., 'ovality_mm': 0.,
            'defects': [{'type': 'diameter_offset', 'offset_mm': .3}],
            'T_world_from_cell': {'t_mm': [.3, .4, 0.]}}))

    def test_splits_are_disjoint_and_pinned(self):
        groups = [set(study.PROTOCOL[k]) for k in
                  ('development_seeds', 'validation_seeds', 'held_out_seeds')]
        self.assertEqual(groups[-1], {101, 202})
        for i, group in enumerate(groups):
            for other in groups[i + 1:]:
                self.assertFalse(group & other)

    def test_signed_errors_nulls_uncertainty_and_no_mutation(self):
        original = record()
        saved = copy.deepcopy(original)
        row = study.evaluate([original], self.root)[0]
        self.assertEqual(original, saved)
        self.assertAlmostEqual(row['errors']['nominal_prior']['diameter_mm']['error_mm'], -.3)
        self.assertTrue(row['errors']['ray_metrology']['diameter_mm']['covered'])
        self.assertIsNone(row['errors']['ray_metrology']['height_mm']['error_mm'])
        self.assertIsNone(row['errors']['hull_aabb']['diameter_mm']['covered'])
        self.assertEqual((row['defect_size_mm'], row['pose_bin']), (.3, 'far'))

    def test_failure_denominators_and_empty_summary(self):
        row = study.evaluate([record()], self.root)[0]
        summary = study.summarize([row])
        height = summary['methods']['ray_metrology']['height_mm']
        self.assertEqual((height['available'], height['missing']), (0, 1))
        self.assertIsNone(height['mae_mm'])
        self.assertIsNone(height['interval_coverage'])
        self.assertEqual(study.summarize([])['attempted'], 0)

    def test_nonfinite_prediction_and_missing_truth_raise(self):
        bad = record()
        bad['predictions']['ray_metrology']['diameter_mm'] = float('nan')
        with self.assertRaises(ValueError):
            study.evaluate([bad], self.root)
        bad = record()
        bad['cell_id'] = 'cell-000002'
        with self.assertRaises(FileNotFoundError):
            study.evaluate([bad], self.root)

    @unittest.skipUnless(HAVE_CV2, 'live ordering requires OpenCV (pip install -r requirements.txt)')
    def test_live_opencv_ordering_and_missing_view(self):
        events = []
        infer = study.infer_run
        load = study.load_truth
        read_text = Path.read_text

        def guarded_read(path, *args, **kwargs):
            if 'truth' in path.parts:
                raise AssertionError('inference attempted truth read')
            return read_text(path, *args, **kwargs)

        def observe_inference(*args):
            events.append('inference')
            with patch.object(Path, 'read_text', guarded_read):
                return infer(*args)

        def observe_truth(*args):
            events.append('truth')
            return load(*args)

        with patch.object(study, 'infer_run', side_effect=observe_inference), \
             patch.object(study, 'load_truth', side_effect=observe_truth), \
             patch.object(study, 'calibrate', wraps=study.calibrate) as calibration, \
             patch.object(study, 'reconstruct', wraps=study.reconstruct) as reconstruction, \
             patch.object(study, 'measure', wraps=study.measure) as measurement:
            report = study.run_study(self.root, seeds=[7], lights=[.7, 1., 1.3], kinds=['nominal'])
        self.assertEqual(events[:3], ['inference'] * 3)
        self.assertTrue(all(e == 'truth' for e in events[3:]))
        self.assertEqual(calibration.call_count, 3)
        self.assertEqual(reconstruction.call_count, 7)
        self.assertEqual(measurement.call_count, 7)
        self.assertEqual(report['summary']['attempted'], 7)
        normal = [r for r in report['records'] if r['arm'] == 'reference' and r['light_scale'] == 1.3]
        self.assertTrue(all(r['reconstruction_status'] == 'ok' for r in normal))
        self.assertTrue(all(r['predictions']['ray_metrology']['diameter_mm'] is not None for r in normal))
        dark = next(r for r in report['records'] if r['arm'] == 'reference' and r['light_scale'] == .7)
        self.assertEqual(dark['decision'], 'inconclusive')
        self.assertIn('SEGMENTATION_FAILED', dark['reason_codes'])
        self.assertEqual(len({r['pose_radius_mm'] for r in report['records']}), 1)
        missing = next(r for r in report['records'] if r['arm'] == 'missing_view')
        self.assertEqual(missing['decision'], 'inconclusive')
        self.assertIn('MISSING_VIEW', missing['reason_codes'])
        self.assertTrue(all(v is None for v in missing['predictions']['ray_metrology'].values()))
        json.dumps(report, allow_nan=False)


if __name__ == '__main__':
    unittest.main()
