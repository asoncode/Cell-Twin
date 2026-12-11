"""Bounded Python inspection orchestration with cooperative cancellation."""
from dataclasses import dataclass, replace
from datetime import datetime, timezone
import logging
from queue import Empty, Full, Queue
from threading import Event, Thread

import numpy as np

from celltwin.controls import Controller, ControllerAction, RejectedMessage
from celltwin.metrology import Decision, inspect_detailed
from simulation.manifest import PublicRun
from vision.calibration import CalibrationSet, save_calibration
from vision.metrology import MeasurementResult, measure
from vision.metrology_v2 import measure2
from vision.reconstruction import reconstruct, save_reconstruction
from vision.reconstruction_v2 import reconstruct2
from .clock import Clock
from .config import PipelineConfig
from .replay import Acquisition, ReplaySource
from .result import InspectionResult
from .store import ResultStore, json_text


@dataclass(frozen=True)
class RunSummary:
    inspected: int
    overflowed: int
    held: int
    queue_high_water: int


class InspectionPipeline:
    """One producer, one worker, one SQLite writer; only public RGB is inspected.

    stop() interrupts acquisition waits and cooperatively holds queued/in-flight
    cells between vision stages. A running NumPy/OpenCV call is allowed to return.
    A pipeline/controller/store instance is used for exactly one fresh run.
    """
    def __init__(self, run: PublicRun, calibration: CalibrationSet,
                 controller: Controller, store: ResultStore, clock: Clock,
                 config: PipelineConfig):
        self.run_input, self.calibration = run, CalibrationSet.from_dict(calibration.to_dict())
        self.controller, self.store, self.clock, self.config = controller, store, clock, config
        if controller.clock is not clock:
            raise ValueError('controller and pipeline must share the same Clock')
        if controller.pending_triggers() or controller.actions() or controller.rejected:
            raise ValueError('pipeline requires a fresh controller')
        self.source = ReplaySource(run, clock, config.inspection_budget_ns)
        cal = self.calibration
        if (cal.run_id != run.manifest.run_id or cal.status != 'ok'
                or set(cal.cameras) != set(self.source.camera_ids)
                or len(cal.cameras) < config.min_views):
            raise ValueError('CALIBRATION_INVALID: missing, failed, or wrong run')
        sizes = {c['camera_id']: c['image_size_px'] for c in run.manifest.cameras}
        limit = min(config.max_reprojection_rms_px, cal.max_reprojection_rms_px)
        for cid, camera in cal.cameras.items():
            if (camera.status != 'ok' or camera.image_size_px != sizes[cid]
                    or camera.reprojection_rms_px > limit
                    or any(rms > limit for rms in camera.per_view_rms_px.values())):
                raise ValueError('CALIBRATION_INVALID: camera quality')
        self.backgrounds = {cid: run.load_rgb(run.manifest.backgrounds[cid])
                            for cid in self.source.camera_ids}
        for cid, image in self.backgrounds.items():
            width, height = sizes[cid]
            if image.dtype != np.uint8 or image.shape != (height, width, 3):
                raise ValueError('INVALID_IMAGE: background')
        self._queue: Queue[Acquisition] = Queue(maxsize=config.queue_maxsize)
        self._stop, self._producer_done, self._failed = Event(), Event(), Event()
        self._errors: list[BaseException] = []
        self._started = False
        self._inspected = self._overflowed = self._held = self._high_water = 0
        self.output_root = store.path.parent.parent

    def stop(self) -> None:
        """Request graceful shutdown; emitted cells are drained to recorded holds."""
        self._stop.set()

    def run(self, max_cells: int | None = None) -> RunSummary:
        if self._started:
            raise RuntimeError('pipeline already used')
        if max_cells is not None and (type(max_cells) is not int or max_cells < 0):
            raise ValueError('max_cells must be a nonnegative integer')
        self._started = True
        producer = Thread(target=self._produce, args=(max_cells,), name='celltwin-acquisition')
        worker = Thread(target=self._work, name='celltwin-inspection')
        worker.start()
        producer.start()
        try:
            while producer.is_alive() or worker.is_alive():
                producer.join(.05)
                worker.join(.05)
        except KeyboardInterrupt:
            self.stop()
            producer.join()
            worker.join()
            raise
        if self._errors:
            raise RuntimeError('inspection runtime failed') from self._errors[0]
        return RunSummary(self._inspected, self._overflowed, self._held, self._high_water)

    def _produce(self, max_cells: int | None) -> None:
        try:
            for record in self.source.records(self._stop, max_cells):
                try:
                    self._queue.put_nowait(record)
                except Full:
                    # Release pixels immediately. One bounded metadata record waits
                    # for space, so overload never creates an unbounded side queue.
                    record = replace(record, frames=replace(record.frames, images={}),
                        reason_codes=tuple(dict.fromkeys((*record.reason_codes, 'QUEUE_OVERFLOW'))))
                    while not self._failed.is_set():
                        try:
                            self._queue.put(record, timeout=.05)
                            break
                        except Full:
                            pass
                self._high_water = max(self._high_water, self._queue.qsize())
                if self._failed.is_set():
                    break
        except BaseException as error:
            self._errors.append(error)
            self.stop()
        finally:
            self._producer_done.set()

    def _work(self) -> None:
        try:
            self.store.open({'schema_version': '1.0', 'run_id': self.run_input.manifest.run_id,
                'seed': str(self.run_input.manifest.seed),
                'created_utc': datetime.now(timezone.utc).isoformat(),
                'config_json': self.config.config_json,
                'effective_config_json': json_text(self.config.to_dict())})
            save_calibration(self.calibration, self.output_root / 'derived/calibration.json')
            while not self._producer_done.is_set() or not self._queue.empty():
                self.controller.expire(self.clock.now_ns())
                try:
                    record = self._queue.get(timeout=.05)
                except Empty:
                    continue
                try:
                    self._inspect(record)
                finally:
                    self._queue.task_done()
            self.controller.expire(self.clock.now_ns())
            self.controller.shutdown(self.clock.now_ns())
        except BaseException as error:
            logging.exception('inspection worker failed')
            self._errors.append(error)
            self._failed.set()
            self.stop()
        finally:
            self.store.close()

    def _inspect(self, record: Acquisition) -> None:
        trigger, frames = record.trigger, record.frames
        accepted = self.controller.trigger_event(trigger, self.clock.now_ns())
        if isinstance(accepted, RejectedMessage):
            self.store.add_rejection(accepted)
            return
        self.store.add_trigger(trigger)
        state = 'TRIGGERED'
        timing = dict(trigger_ns=trigger.trigger_ns, acquired_ns=frames.acquired_ns,
                      reconstructed_ns=None, measured_ns=None, decided_ns=None, actioned_ns=None)
        measurement = None
        decision, codes = Decision.INCONCLUSIVE, list(record.reason_codes)
        if 'QUEUE_OVERFLOW' in codes:
            self._overflowed += 1

        def cancelled() -> bool:
            if self._stop.is_set() or self.clock.now_ns() > trigger.deadline_ns:
                if 'DEADLINE_EXCEEDED' not in codes:
                    codes.append('DEADLINE_EXCEEDED')
                return True
            return False

        def transitioned(next_state: str, stamp: str) -> None:
            nonlocal state
            timing[stamp] = self.clock.now_ns()
            with self.store.connection:
                self.store.transition(trigger, state, next_state, timing[stamp])
            state = next_state

        try:
            if not codes and not cancelled():
                if (frames.run_id, frames.trigger_id, frames.cell_id) != (
                        trigger.run_id, trigger.trigger_id, trigger.cell_id):
                    codes.append('ID_MISMATCH')
                else:
                    with self.store.connection:
                        self.store.transition(trigger, state, 'ACQUIRED', frames.acquired_ns)
                    state = 'ACQUIRED'
                    if self.config.estimator == 'v2':
                        rec = reconstruct2(frames, self.calibration, self.backgrounds,
                                           self.config.reconstruction_config())
                    else:
                        rec = reconstruct(frames, self.calibration, self.backgrounds,
                                          self.config.reconstruction_config())
                    timing['reconstructed_ns'] = self.clock.now_ns()
                    if (rec.run_id, rec.trigger_id, rec.cell_id) != (
                            trigger.run_id, trigger.trigger_id, trigger.cell_id):
                        codes.append('ID_MISMATCH')
                    elif rec.status != 'ok':
                        codes.extend(rec.reason_codes or ['RECONSTRUCTION_FAILED'])
                    else:
                        transitioned('RECONSTRUCTED', 'reconstructed_ns')
                        save_reconstruction(rec, self.output_root /
                            f'derived/reconstruction/{trigger.cell_id}.npz')
                        if not cancelled():
                            if self.config.estimator == 'v2':
                                measured = measure2(rec, self.calibration)
                            else:
                                measured = measure(rec, self.calibration)
                            timing['measured_ns'] = self.clock.now_ns()
                            if (measured.run_id, measured.trigger_id, measured.cell_id) != (
                                    trigger.run_id, trigger.trigger_id, trigger.cell_id):
                                codes.append('ID_MISMATCH')
                            else:
                                measurement = MeasurementResult.from_dict(measured.to_dict())
                                transitioned('MEASURED', 'measured_ns')
                                if not cancelled():
                                    decision, codes = inspect_detailed(measurement,
                                        self.config.criteria, self.config.min_coverage)
        except Exception:
            logging.exception('inspection failed for %s', trigger.cell_id)
            codes.append('INTERNAL_ERROR')
            decision = Decision.INCONCLUSIVE
        if cancelled():
            decision = Decision.INCONCLUSIVE
        if codes and decision is Decision.PASS:
            decision = Decision.INCONCLUSIVE
        if decision is Decision.INCONCLUSIVE and not codes:
            codes = ['INTERNAL_ERROR']
        timing['decided_ns'] = self.clock.now_ns()
        result = InspectionResult(trigger.run_id, trigger.trigger_id.replace('trg-', 'res-', 1),
            trigger.trigger_id, trigger.cell_id, decision.value, list(dict.fromkeys(codes)),
            self.config.to_dict()['criteria'], self.config.min_coverage,
            measurement.to_dict() if measurement else None,
            {'image_refs': frames.image_refs, 'calibration_ref': 'derived/calibration.json'},
            timing, trigger.deadline_ns,
            {'celltwin_version': '0.1.0', 'git_commit': None, 'native_used': False})
        self.controller.expire(self.clock.now_ns())
        action = self.controller.get_action(trigger.run_id, trigger.trigger_id)
        if action is None:
            action = self.controller.submit_result(result, self.clock.now_ns())
            if isinstance(action, RejectedMessage):
                self.store.add_rejection(action)
                self.controller.shutdown(self.clock.now_ns())
                action = self.controller.get_action(trigger.run_id, trigger.trigger_id)
        if not isinstance(action, ControllerAction):
            raise RuntimeError('accepted trigger has no terminal action')
        timing['actioned_ns'] = action.actioned_ns
        self.store.finish(trigger, result, action, state)
        self._inspected += 1
        self._held += action.action == 'hold'
