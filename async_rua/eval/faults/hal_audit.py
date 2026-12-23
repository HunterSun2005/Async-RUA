"""Observe actual acceptance at the same fence used by v3 dispatch."""

from __future__ import annotations


class GhostAuditHAL:
    def __init__(self, inner_hal, guard):
        self.inner = inner_hal
        self.guard = guard
        self.records = []
        self.ghost_count = 0
        self._epochs = {}

    def __getattr__(self, name):
        return getattr(self.inner, name)

    def _audit(self, seg_id, epoch, result):
        status = result.status if hasattr(result, "status") else ("accepted" if result else "rejected")
        current = self.guard.epoch_id
        self.records.append(dict(seg_id=seg_id, cmd_epoch=epoch, guard_epoch=current, status=status))
        if status in ("accepted", "blended"):
            self._epochs[seg_id] = epoch
            if epoch < current:
                self.ghost_count += 1
        return result

    def send_motion(self, cmd, *args, **kwargs):
        with self.guard.dispatch_lock:
            return self._audit(cmd.cmd_id, cmd.epoch_id, self.inner.send_motion(cmd, *args, **kwargs))

    # Optional methods must stay absent on HALs without servo or local control.
    @property
    def send_local_motion(self):
        send = self.inner.send_local_motion

        def audited(cmd, *args, **kwargs):
            with self.guard.dispatch_lock:
                return self._audit(cmd.cmd_id, cmd.epoch_id, send(cmd, *args, **kwargs))

        return audited

    @property
    def retarget(self):
        retarget = self.inner.retarget

        def audited(cmd_id, *args, **kwargs):
            with self.guard.dispatch_lock:
                epoch = self._epochs.get(cmd_id)
                if epoch is None:
                    flight = self.inner.get_state().in_flight_cmd
                    epoch = flight.epoch_id if flight and flight.cmd_id == cmd_id else self.guard.epoch_id
                return self._audit(cmd_id, epoch, retarget(cmd_id, *args, **kwargs))

        return audited
