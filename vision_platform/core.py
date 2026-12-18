"""`Platform`: one object that wires every service to one workspace. The GUI holds a Platform and nothing else."""
from pathlib import Path

from .config import load_config
from .engine import engine_status
from .requirements import Requirements
from .services.catalog import CatalogService
from .services.datasets import DatasetService
from .services.evaluation import EvaluationService
from .services.inference import ModelCache
from .services.inspection import InspectionService
from .services.models import ModelRegistry, SpecialistRegistry
from .services.training import TrainingService
from .services.workflow import WorkflowService
from .storage import Workspace


class Platform:
    def __init__(self, cfg=None):
        self.cfg = cfg or load_config()
        self.ws = Workspace(self.cfg.workspace)
        from .settings import apply_overrides
        self.settings_problems = apply_overrides(self.cfg, self.ws.root)
        from . import camera                                      # station camera backend (Windows / Raspberry Pi)
        camera.configure(self.cfg.get("camera"))
        self.catalog = CatalogService(self.ws)
        from .services import catalog as _catalog                # configured cycle duration of new recipes
        afs = int((self.cfg.get("cycle") or {}).get("default_auto_finish_s", _catalog.DEFAULT_RULES["auto_finish_s"]))
        if afs in _catalog.AUTO_FINISH_CHOICES:
            _catalog.DEFAULT_RULES["auto_finish_s"] = afs
        self.catalog.ensure_packet_type_scopes()           # one-time, idempotent (packet types get their product)
        self.datasets = DatasetService(self.ws, self.catalog, self.cfg)
        self.models = ModelRegistry(self.ws)
        self.specialists = SpecialistRegistry(self.ws, self.models)
        # quality requirements per task type / class risk - validated here: an invalid governed configuration
        # stops the platform instead of silently running with wrong gates
        self.requirements = Requirements(self.cfg, self.catalog, self._specialist_bound)
        self.datasets.requirements = self.requirements
        # architecture of each registered detector (yolov8n / yolo11n / yolo11s ...), read from its own network
        from .architectures import ArchitectureIndex
        self.architectures = ArchitectureIndex(self.models)
        self.model_cache = ModelCache(self.models, self.cfg["inference"])
        self.evaluation = EvaluationService(self.ws, self.cfg, self.catalog, self.datasets, self.models, self.model_cache,
                                            self.specialists)
        self.evaluation.requirements = self.requirements
        self.training = TrainingService(self.ws, self.cfg, self.datasets, self.models)
        self.inspection = InspectionService(self.ws, self.cfg, self.catalog, self.models, self.model_cache,
                                            self.evaluation, self.specialists)
        self.workflow = WorkflowService(self.catalog, self.datasets, self.models, self.evaluation)
        from .services.impact import ImpactService
        from .services.taxonomy import TaxonomyService
        from .specialists import native_classes

        def _native():
            rec = self.specialists.deployed()
            return native_classes(self.cfg, rec) if rec else set()
        self.taxonomy = TaxonomyService(self.ws, self.catalog, self.datasets, self.models, _native)
        from .services.deletion import DeletionService
        self.deletion = DeletionService(self.ws, self.catalog, self.datasets, self.models,
                                        live=lambda: self.inspection.live, taxonomy=self.taxonomy)
        from .services.purge import DataCleanupService
        self.purge = DataCleanupService(self.ws, self.catalog, self.datasets, self.models, self.deletion, self.taxonomy)
        from .services.cleanup import CleanupService
        self.cleanup = CleanupService(self.ws, self.cfg, self.catalog, self.datasets, self.taxonomy,
                                      lambda: Path(self.cfg["backup"]["dir"]))
        from .services.diagnosis import DiagnosisService
        self.diagnosis = DiagnosisService(self.evaluation, self.models, self.datasets, self.catalog, self.requirements)
        self.impact = ImpactService(self.catalog, self.datasets, self.models, self.evaluation, self.requirements,
                                    self._specialist_bound)
        self.training.live_inspection_active = lambda: bool(self.inspection.live and self.inspection.live.source_running)
        self.inspection.training = self.training
        from .services.verification import VerificationService
        self.verification = VerificationService(self.ws, self.cfg, self.catalog, self.datasets, self.models,
                                                self.specialists, self.model_cache)
        self.verification.training = self.training
        self.evaluation.verification = self.verification
        self.inspection.verification = self.verification
        self.inspection.datasets = self.datasets
        from .services.augment import AugmentService, AugmentTrainRuns
        self.augment = AugmentService(self.ws, self.cfg, self.datasets)
        self.training.augment = self.augment
        self.augment_runs = AugmentTrainRuns(self.ws, self.cfg, self.datasets, self.augment, self.training,
                                             self.evaluation)
        from .services.cycles import CycleService
        self.cycles = CycleService(self.ws, self.cfg, self.catalog, self.datasets, self.models, self.model_cache,
                                   self.specialists, self.verification)
        from .services.lifecycle import RegistryPolicy
        self.policy = RegistryPolicy(self.cfg, self.models, self.evaluation, self.datasets, self.catalog,
                                     self.training, self.verification)
        from .services.qualification import QualificationService
        self.qualification = QualificationService(self.ws, self.cfg, self.evaluation, self.models, self.datasets,
                                                  self.catalog)
        self.augment_runs.qualification, self.augment_runs.inspection = self.qualification, self.inspection
        self.augment_runs.models = self.models
        from .services.ownership import OwnershipService
        self.ownership = OwnershipService(self.ws, self.catalog, self.datasets, self.models)
        from .services.recognition import RecognitionService
        self.recognition = RecognitionService(self.ws, self.cfg, self.datasets, self.inspection)

    def engine_status(self):
        return engine_status(self.cfg)

    def _specialist_bound(self):
        """Classes an identity specialist acts on: declared bindings + the deployed specialist's native classes."""
        bound = set(self.catalog.specialist_aliases())
        try:
            rec = self.specialists.deployed()
        except Exception:
            rec = None
        if rec:
            from .specialists import native_classes
            bound |= native_classes(self.cfg, rec)
        return bound

    def active_recipe_classes(self, task_type="detection"):
        """Classes of every ACTIVE recipe of a task type: a model deployed for it must output all of them."""
        from .tasktypes import task_of
        out = []
        for p, v in self.catalog.variants():
            r = self.catalog.active_revision(p["id"], v["id"])
            if r and task_of(r) == task_type:
                out += [c for c in self.catalog.required_classes(r) if c not in out]
        return out

    def deploy_model(self, model_id, reason, rollback=False):
        task = self.models.get_model(model_id)["task_type"]
        return self.models.deploy(model_id, reason, self.active_recipe_classes(task), rollback=rollback)

    def health(self):
        """Storage problems the user must see (corrupted / missing files, dangling pointers, torn CSV rows)."""
        from .backup import health
        return health(self.ws.root)

    def is_empty(self):
        return not self.catalog.list_products() and not self.models.list_models()
