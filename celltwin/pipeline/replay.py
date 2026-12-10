"""Public RGB replay with scheduled station timestamps and interruptible waits."""
import logging
from dataclasses import dataclass
from threading import Event
from typing import Iterator

from celltwin.controls import Trigger
from simulation.manifest import PublicRun
from .clock import Clock, VirtualClock
from .frames import FrameSet


@dataclass(frozen=True)
class Acquisition:
    trigger: Trigger
    frames: FrameSet
    reason_codes: tuple[str, ...] = ()


class ReplaySource:
    """Replay only a PublicRun. IDs are validated before any acquisition starts."""
    def __init__(self, run: PublicRun, clock: Clock, budget_ns: int):
        if not isinstance(run, PublicRun):
            raise TypeError('replay requires PublicRun')
        self.run, self.clock, self.budget_ns = run, clock, budget_ns
        ids = [c['cell_id'] for c in run.manifest.cells]
        if len(ids) != len(set(ids)):
            raise ValueError('DUPLICATE_ID: cell IDs')
        cameras = [c['camera_id'] for c in run.manifest.cameras]
        if len(cameras) != len(set(cameras)):
            raise ValueError('DUPLICATE_ID: camera IDs')
        for index, cell in enumerate(run.manifest.cells, 1):
            Trigger(run.manifest.run_id, f'trg-{index:06d}', cell['cell_id'],
                    cell['t_offset_ns'], cell['t_offset_ns'] + budget_ns)
            if (type(cell['t_offset_ns']) is not int or cell['t_offset_ns'] < 0
                    or set(cell['frames']) - set(cameras)
                    or any(type(f['exposure_offset_ns']) is not int
                           for f in cell['frames'].values())):
                raise ValueError('SCHEMA_INVALID: replay schedule')
        self.camera_ids = sorted(cameras)

    def records(self, stop: Event, max_cells: int | None = None) -> Iterator[Acquisition]:
        """Yield scheduled frames. Virtual time advances to each scheduled trigger."""
        epoch = self.clock.now_ns()
        cells = sorted(self.run.manifest.cells, key=lambda c: c['t_offset_ns'])
        for index, cell in enumerate(cells[:max_cells], 1):
            due = epoch + cell['t_offset_ns']
            if isinstance(self.clock, VirtualClock):
                self.clock.advance(max(0, due - self.clock.now_ns()))
            while self.clock.now_ns() < due and not stop.is_set():
                stop.wait(min(.05, (due - self.clock.now_ns()) / 1e9))
            if stop.is_set():
                break
            trigger = Trigger(self.run.manifest.run_id, f'trg-{index:06d}',
                              cell['cell_id'], due, due + self.budget_ns)
            images, refs, exposures, codes = {}, {}, {}, []
            for cid, frame in cell['frames'].items():
                refs[cid] = frame['path']
                exposures[cid] = due + frame['exposure_offset_ns']
                try:
                    images[cid] = self.run.load_rgb(frame['path'])
                except (OSError, ValueError):
                    codes.append('INVALID_IMAGE')
                except Exception:
                    logging.exception('acquisition failed for %s/%s', cell['cell_id'], cid)
                    codes.append('INTERNAL_ERROR')
            missing = sorted(set(self.camera_ids) - set(images))
            if missing:
                codes.append('MISSING_VIEW')
            yield Acquisition(trigger, FrameSet(trigger.run_id, trigger.trigger_id,
                trigger.cell_id, sorted(images), images, refs, exposures,
                self.clock.now_ns(), missing), tuple(dict.fromkeys(codes)))
