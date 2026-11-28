"""Reset experimental state between drained trials on a resident model."""

from pathlib import Path

from reference_scheduler import ReferenceScheduler
from vllm_ascend.core.compute_service_scheduler import ComputeServiceScheduler
from vllm_ascend.core.compute_service import CostModel, ServiceLedger


class TrialScheduler(ReferenceScheduler):
    def add_request(self, request):
        trial = (request.sampling_params.extra_args or {}).get("trial")
        if trial:
            if self.ledger.active or self.pending_work:
                raise RuntimeError("A new trial requires a drained engine")
            self.replay = trial["replay"]
            self.accounting = trial["accounting"]
            self.quantum = trial["quantum"]
            self.cost_model = CostModel(**trial["coefficients"])
            self.profiled_coefficients = trial["profiled_coefficients"]
            self.ledger = ServiceLedger()
            self.deficits.clear()
            self.positions.clear()
            self.token_progress.clear()
            self.batch_number = 0
            self.service_log = Path(trial["log"])
        super().add_request(request)

    def schedule(self):
        if getattr(self, "replay", False):
            return super().schedule()
        return ComputeServiceScheduler.schedule(self)
