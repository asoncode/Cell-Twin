"""Small deterministic virtual-controller seed, no hardware I/O."""
from .metrology import Decision

class Controller:
    def __init__(self):
        self.pending = {}
        self.completed = {}

    def trigger(self, cell_id, deadline):
        if cell_id in self.pending or cell_id in self.completed:
            raise ValueError('duplicate cell ID')
        self.pending[cell_id] = deadline

    def result(self, cell_id, decision, now):
        if cell_id not in self.pending:
            raise ValueError('unknown or completed cell ID')
        deadline = self.pending.pop(cell_id)
        action = 'hold' if now > deadline or decision not in (Decision.PASS,Decision.FAIL) else ('continue' if decision == Decision.PASS else 'reject')
        self.completed[cell_id] = action
        return action

    def expire(self, now):
        expired = [key for key, deadline in self.pending.items() if now > deadline]
        for key in expired:
            self.result(key, Decision.INCONCLUSIVE, now)
        return expired
