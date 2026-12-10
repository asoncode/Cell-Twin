"""Traceability, bounded overload, cancellation and public-only replay tests."""
import copy
from dataclasses import replace
import json
from pathlib import Path
import sqlite3
import tempfile
from threading import Event
import unittest
from unittest.mock import patch

import numpy as np

from celltwin.controls import Controller, Trigger
from celltwin.pipeline import (FrameSet, InspectionPipeline, InspectionResult,
    PipelineConfig, ReplaySource, ResultStore, VirtualClock)
from simulation.generate import generate_run
from simulation.manifest import PublicRun
from vision.calibration import CalibrationSet, CameraCalibration, HAVE_CV2, calibrate
from vision.metrology import Feature, MeasurementResult
from vision.reconstruction import Reconstruction


def fake_reconstruction(frames, cal, backgrounds, config):
    return Reconstruction(frames.run_id, frames.trigger_id, frames.cell_id, 'ok', [],
        frames.camera_ids, np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., 0., 1.]]),
        config.voxel_size_mm, {}, coverage=1.)


def fake_measurement(rec, cal):
    return MeasurementResult(rec.run_id, rec.trigger_id, rec.cell_id, 'ok', [],
        {'R': np.eye(3).tolist(), 't_mm': [0., 0., 0.]}, 46., 80., .01, .01,
        {'diameter_mm': .01, 'height_mm': .01, 'ovality_mm': .01}, 1.,
        [Feature('dent_depth_mm', None, False, ['NOT_OBSERVABLE']),
         Feature('bulge_max_mm', 0., True, [], .01)])


class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = tempfile.TemporaryDirectory()
        cls.root = generate_run(7, Path(cls.data.name) / 'source', {'kinds': ['nominal'],
            'image_size_px': [320, 240], 'with_masks': False})
        cls.public = PublicRun.open(cls.root / 'public')
        camera = CameraCalibration('ok', [320, 240],
            [[500., 0., 160.], [0., 500., 120.], [0., 0., 1.]], [0.] * 5,
            {'R': np.eye(3).tolist(), 't_mm': [0., 0., 300.]}, .2, 6)
        cls.calibration = CalibrationSet(cls.public.manifest.run_id, 'ok',
            {f'cam{i}': camera for i in range(4)})

    @classmethod
    def tearDownClass(cls):
        cls.data.cleanup()

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.clock = VirtualClock()

    def make_pipeline(self, public=None, config=None, calibration=None, name='run'):
        store = ResultStore(Path(self.temp.name) / name / 'results/celltwin.sqlite')
        return InspectionPipeline(public or self.public, calibration or self.calibration,
            Controller(clock=self.clock), store, self.clock, config or PipelineConfig())

    def run_mocked(self, pipeline, **kwargs):
        with patch('celltwin.pipeline.pipeline.reconstruct', side_effect=fake_reconstruction), \
             patch('celltwin.pipeline.pipeline.measure', side_effect=fake_measurement):
            return pipeline.run(**kwargs)

    def rows(self, pipeline, table):
        connection = sqlite3.connect(pipeline.store.path)
        connection.row_factory = sqlite3.Row
        try:
            return [dict(row) for row in connection.execute('SELECT * FROM ' + table)]
        finally:
            connection.close()

    def test_traceability_and_round_trip(self):
        pipeline = self.make_pipeline()
        self.assertEqual(self.run_mocked(pipeline).inspected, 1)
        record = ResultStore.read_results(pipeline.store.path)[0]
        self.assertEqual(InspectionResult.from_dict(record).to_dict(), record)
        trigger = self.rows(pipeline, 'triggers')[0]
        action = self.rows(pipeline, 'controller_actions')[0]
        self.assertEqual(record['trigger_id'], trigger['trigger_id'])
        self.assertEqual(record['result_id'], action['result_id'])
        self.assertEqual(record['cell_id'], action['cell_id'])
        self.assertEqual(action['action'], 'continue')
        self.assertTrue(all(type(t) is int for t in record['timing_ns'].values()))
        self.assertEqual(record['inputs']['image_refs'],
            {cid: frame['path'] for cid, frame in self.public.manifest.cells[0]['frames'].items()})
        self.assertFalse(record['software']['native_used'])
        states = self.rows(pipeline, 'state_transitions')
        self.assertEqual([r['to_state'] for r in states],
            ['TRIGGERED', 'ACQUIRED', 'RECONSTRUCTED', 'MEASURED', 'DECIDED', 'ACTIONED'])
        self.assertEqual(json.loads(pipeline.store.path.with_name('events.jsonl').read_text())
                         ['result'], record)
        self.assertTrue((pipeline.output_root / record['inputs']['calibration_ref']).exists())
        with self.assertRaises(RuntimeError):
            pipeline.run()

    def test_frames_round_trip(self):
        record = next(ReplaySource(self.public, self.clock, 100).records(Event()))
        frames = FrameSet.from_dict(record.frames.to_dict())
        for cid in frames.camera_ids:
            np.testing.assert_array_equal(frames.images[cid], record.frames.images[cid])

    def test_invalid_configuration_and_clock(self):
        for value in ({'queue_maxsize': 0}, {'queue_maxsize': True}, {'typo': 1},
                      {'min_coverage': float('nan')}, {'use_native': 1},
                      {'criteria': {'height_mm': {'nominal': 80., 'tolerance': 0}}}):
            with self.subTest(value=value), self.assertRaises((ValueError, TypeError)):
                PipelineConfig.from_dict(value)
        self.clock.advance(10)
        with self.assertRaises(ValueError):
            self.clock.set(9)
        with self.assertRaises(ValueError):
            self.clock.advance(True)
        with self.assertRaises(ValueError):
            self.make_pipeline(calibration=replace(self.calibration, run_id='wrong'))
        with self.assertRaises(ValueError):
            self.make_pipeline(calibration=replace(self.calibration, cameras={}))
        config = PipelineConfig.from_dict({'min_coverage': 0})
        self.assertEqual(json.loads(config.config_json), {'min_coverage': 0})

    def test_duplicate_and_invalid_ids_fail_before_run(self):
        manifest = replace(self.public.manifest, cells=self.public.manifest.cells * 2)
        with self.assertRaisesRegex(ValueError, 'DUPLICATE_ID'):
            self.make_pipeline(public=replace(self.public, manifest=manifest))
        cell = copy.deepcopy(self.public.manifest.cells[0])
        cell['cell_id'] = '../invalid'
        with self.assertRaises(ValueError):
            self.make_pipeline(public=replace(self.public,
                manifest=replace(self.public.manifest, cells=(cell,))))

    def test_stage_exception_becomes_hold_and_run_continues(self):
        first = copy.deepcopy(self.public.manifest.cells[0])
        second = dict(first, cell_id='cell-000002')
        run = replace(self.public, manifest=replace(self.public.manifest, cells=(first, second)))
        pipeline = self.make_pipeline(public=run)
        calls = 0
        def fail_once(*args):
            nonlocal calls
            calls += 1
            if calls == 1:
                raise RuntimeError('injected')
            return fake_reconstruction(*args)
        with patch('celltwin.pipeline.pipeline.reconstruct', side_effect=fail_once), \
             patch('celltwin.pipeline.pipeline.measure', side_effect=fake_measurement), \
             self.assertLogs(level='ERROR'):
            summary = pipeline.run()
        self.assertEqual(summary.held, 1)
        self.assertEqual(summary.inspected, 2)
        records = ResultStore.read_results(pipeline.store.path)
        record = next(r for r in records if r['cell_id'] == first['cell_id'])
        self.assertIn('INTERNAL_ERROR', record['reason_codes'])
        self.assertIsNone(record['measurement'])
        self.assertEqual(next(r for r in records if r['cell_id'] == second['cell_id'])['decision'], 'pass')

    def test_wrong_image_shape_is_held(self):
        pipeline = self.make_pipeline()
        with patch.object(PublicRun, 'load_rgb', return_value=np.zeros((1, 1, 3), np.uint8)):
            pipeline.run()
        self.assertIn('INVALID_IMAGE', ResultStore.read_results(pipeline.store.path)[0]['reason_codes'])

    def test_missing_corrupt_and_skewed_observations_never_pass(self):
        for fault, expected in [('missing', 'MISSING_VIEW'), ('corrupt', 'INVALID_IMAGE'),
                                ('skew', 'SYNC_VIOLATION')]:
            cell = copy.deepcopy(self.public.manifest.cells[0])
            if fault == 'missing':
                del cell['frames']['cam0']
            elif fault == 'corrupt':
                cell['frames']['cam0']['path'] = 'absent.png'
            else:
                cell['frames']['cam0']['exposure_offset_ns'] = 2_000_000
            run = replace(self.public, manifest=replace(self.public.manifest, cells=(cell,)))
            pipeline = self.make_pipeline(public=run, name=fault)
            pipeline.run()
            record = ResultStore.read_results(pipeline.store.path)[0]
            self.assertEqual(record['decision'], 'inconclusive')
            self.assertIn(expected, record['reason_codes'])
            self.assertEqual(self.rows(pipeline, 'controller_actions')[0]['action'], 'hold')

    def test_deadline_stops_before_metrology_and_exactly_once(self):
        pipeline = self.make_pipeline(config=PipelineConfig(inspection_budget_ns=100))
        def delayed(*args):
            self.clock.advance(101)
            return fake_reconstruction(*args)
        with patch('celltwin.pipeline.pipeline.reconstruct', side_effect=delayed), \
             patch('celltwin.pipeline.pipeline.measure') as metrology:
            pipeline.run()
        metrology.assert_not_called()
        record = ResultStore.read_results(pipeline.store.path)[0]
        self.assertIn('DEADLINE_EXCEEDED', record['reason_codes'])
        self.assertIsNotNone(record['timing_ns']['reconstructed_ns'])
        self.assertIsNone(record['timing_ns']['measured_ns'])
        self.assertEqual(len(self.rows(pipeline, 'controller_actions')), 1)
        self.assertFalse(pipeline.controller.pending_triggers())

    def test_deadline_is_inclusive(self):
        pipeline = self.make_pipeline(config=PipelineConfig(inspection_budget_ns=100))
        def at_boundary(*args):
            self.clock.advance(100)
            return fake_measurement(*args)
        with patch('celltwin.pipeline.pipeline.reconstruct', side_effect=fake_reconstruction), \
             patch('celltwin.pipeline.pipeline.measure', side_effect=at_boundary):
            pipeline.run()
        self.assertEqual(self.rows(pipeline, 'controller_actions')[0]['action'], 'continue')

    def test_result_identity_mismatch_is_held(self):
        pipeline = self.make_pipeline()
        def wrong(*args):
            return replace(fake_measurement(*args), cell_id='other')
        with patch('celltwin.pipeline.pipeline.reconstruct', side_effect=fake_reconstruction), \
             patch('celltwin.pipeline.pipeline.measure', side_effect=wrong):
            pipeline.run()
        self.assertIn('ID_MISMATCH', ResultStore.read_results(pipeline.store.path)[0]['reason_codes'])

    def test_backpressure_is_bounded_and_all_triggers_traceable(self):
        pipeline = self.make_pipeline(config=PipelineConfig(queue_maxsize=1))
        first_started, overflow_seen = Event(), Event()
        original_put = pipeline._queue.put
        def observe_put(item, block=True, timeout=None):
            if 'QUEUE_OVERFLOW' in item.reason_codes:
                self.assertFalse(item.frames.images)
                overflow_seen.set()
            return original_put(item, block=block, timeout=timeout)
        source_record = next(pipeline.source.records(Event()))
        def records(stop, maximum):
            for index in range(6):
                if index == 1:
                    self.assertTrue(first_started.wait(5))
                trigger = replace(source_record.trigger, trigger_id=f'trg-{index+1:06d}',
                                  cell_id=f'cell-{index+1:06d}')
                yield replace(source_record, trigger=trigger, frames=replace(source_record.frames,
                    trigger_id=trigger.trigger_id, cell_id=trigger.cell_id))
        def slow(*args):
            first_started.set()
            self.assertTrue(overflow_seen.wait(5))
            return fake_reconstruction(*args)
        with patch.object(pipeline.source, 'records', side_effect=records), \
             patch.object(pipeline._queue, 'put', side_effect=observe_put), \
             patch('celltwin.pipeline.pipeline.reconstruct', side_effect=slow), \
             patch('celltwin.pipeline.pipeline.measure', side_effect=fake_measurement):
            summary = pipeline.run()
        self.assertGreater(summary.overflowed, 0)
        self.assertLessEqual(summary.queue_high_water, 1)
        self.assertEqual(summary.inspected, 6)
        self.assertEqual(len(self.rows(pipeline, 'controller_actions')), 6)
        for record in ResultStore.read_results(pipeline.store.path):
            if 'QUEUE_OVERFLOW' in record['reason_codes']:
                self.assertEqual(record['decision'], 'inconclusive')

    def test_graceful_shutdown_drains_queue(self):
        first = self.public.manifest.cells[0]
        second = dict(first, cell_id='cell-000002')
        run = replace(self.public, manifest=replace(self.public.manifest, cells=(first, second)))
        pipeline = self.make_pipeline(public=run)
        def stop_during_stage(*args):
            self.assertTrue(pipeline._producer_done.wait(5))
            pipeline.stop()
            return fake_reconstruction(*args)
        with patch('celltwin.pipeline.pipeline.reconstruct', side_effect=stop_during_stage), \
             patch('celltwin.pipeline.pipeline.measure') as metrology:
            summary = pipeline.run()
        metrology.assert_not_called()
        self.assertEqual(summary.inspected, 2)
        self.assertEqual([a['action'] for a in self.rows(pipeline, 'controller_actions')], ['hold', 'hold'])
        self.assertFalse(pipeline.controller.pending_triggers())

    def test_store_refuses_overwrite_and_foreign_keys(self):
        pipeline = self.make_pipeline()
        self.run_mocked(pipeline)
        before = ResultStore.read_results(pipeline.store.path)
        second = self.make_pipeline()
        with self.assertLogs(level='ERROR'), self.assertRaises(RuntimeError):
            self.run_mocked(second)
        self.assertEqual(ResultStore.read_results(pipeline.store.path), before)
        store = ResultStore(Path(self.temp.name) / 'empty/results/celltwin.sqlite')
        store.open({'schema_version': '1.0'})
        self.addCleanup(store.close)
        self.assertEqual(store.connection.execute('PRAGMA foreign_keys').fetchone()[0], 1)
        self.assertEqual(store.connection.execute('PRAGMA journal_mode').fetchone()[0], 'wal')
        store.add_trigger(Trigger('run', 'trg', 'cell', 0, 100))
        with self.assertRaises(sqlite3.IntegrityError):
            store.add_trigger(Trigger('run', 'trg', 'cell', 0, 100))

    def test_no_cells_shuts_down_cleanly(self):
        pipeline = self.make_pipeline()
        self.assertEqual(pipeline.run(max_cells=0).inspected, 0)
        self.assertEqual(ResultStore.read_results(pipeline.store.path), [])

    @unittest.skipUnless(HAVE_CV2, 'OpenCV required to estimate calibration from RGB')
    def test_real_vision_and_absent_truth_identical(self):
        calibration = calibrate(self.public)
        pipeline = self.make_pipeline(calibration=calibration,
            config=PipelineConfig(voxel_size_mm=1.), name='real')
        pipeline.run()
        before = ResultStore.read_results(pipeline.store.path)[0]
        self.assertIsNotNone(before['measurement'])
        self.assertEqual(before['measurement']['status'], 'ok')
        saved = self.root / 'truth-hidden'
        (self.root / 'truth').rename(saved)
        try:
            repeated = self.make_pipeline(calibration=calibration,
                config=PipelineConfig(voxel_size_mm=1.), name='without')
            repeated.run()
        finally:
            saved.rename(self.root / 'truth')
        self.assertEqual(before, ResultStore.read_results(repeated.store.path)[0])


if __name__ == '__main__':
    unittest.main()
