"""
Shadow Mode Disagreement Detection Engine
==========================================
Runs a 'deployed' model and a 'challenger' model in parallel on the same
driving input. Detects, scores, and logs disagreements — exactly how Tesla
validates new Autopilot versions before fleet deployment.

Architecture:
  - ModelRegistry: manages deployed vs challenger model versions
  - ShadowEngine: parallel inference + disagreement detection
  - DisagreementScorer: severity scoring (critical / moderate / minor)
  - EventLogger: structured logging for offline analysis

Author: Yashaswini Dinesh
"""

import time
import uuid
import logging
from dataclasses import dataclass, field, asdict
from enum import Enum
from typing import Optional, Callable, Any
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Data Classes
# ─────────────────────────────────────────────────────────────────────────────

class DisagreementSeverity(Enum):
    CRITICAL  = "critical"   # models disagree on safety-critical class
    MODERATE  = "moderate"   # models disagree on important class
    MINOR     = "minor"      # small confidence gap, same class
    AGREEMENT = "agreement"  # models agree


@dataclass
class ModelPrediction:
    """Single model output for one sample."""
    model_id: str
    class_id: int
    class_name: str
    confidence: float
    logits: np.ndarray
    latency_ms: float
    timestamp: float = field(default_factory=time.time)


@dataclass
class DisagreementEvent:
    """Records a disagreement between deployed and challenger models."""
    event_id: str
    severity: DisagreementSeverity
    deployed: ModelPrediction
    challenger: ModelPrediction

    # Disagreement metrics
    class_match: bool
    confidence_delta: float    # |deployed_conf - challenger_conf|
    kl_divergence: float       # KL(deployed || challenger)
    js_divergence: float       # Jensen-Shannon divergence (symmetric)

    # Input metadata
    input_hash: str
    sample_id: Optional[str] = None
    scene_context: Optional[dict] = None
    timestamp: float = field(default_factory=time.time)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["severity"] = self.severity.value
        d["deployed"]["logits"] = self.deployed.logits.tolist()
        d["challenger"]["logits"] = self.challenger.logits.tolist()
        return d


# ─────────────────────────────────────────────────────────────────────────────
# Model Registry
# ─────────────────────────────────────────────────────────────────────────────

class ModelVersion:
    """Wraps a PyTorch model with metadata."""
    def __init__(self, model: nn.Module, model_id: str, version: str,
                 class_names: list, device: torch.device):
        self.model = model.to(device).eval()
        self.model_id = model_id
        self.version = version
        self.class_names = class_names
        self.device = device

    @torch.no_grad()
    def predict(self, x: torch.Tensor) -> ModelPrediction:
        t0 = time.perf_counter()
        x = x.to(self.device)

        logits = self.model(x)
        probs = F.softmax(logits, dim=-1).squeeze(0).cpu().numpy()

        latency_ms = (time.perf_counter() - t0) * 1000
        class_id = int(probs.argmax())

        return ModelPrediction(
            model_id=self.model_id,
            class_id=class_id,
            class_name=self.class_names[class_id],
            confidence=float(probs[class_id]),
            logits=probs,
            latency_ms=latency_ms,
        )


class ModelRegistry:
    """
    Manages deployed and challenger model versions.
    The deployed model is the production model;
    the challenger runs in shadow mode (its outputs never affect the vehicle).
    """
    def __init__(self):
        self._deployed: Optional[ModelVersion] = None
        self._challenger: Optional[ModelVersion] = None

    def register_deployed(self, model: nn.Module, model_id: str,
                          version: str, class_names: list,
                          device: torch.device = torch.device("cpu")):
        self._deployed = ModelVersion(model, model_id, version,
                                       class_names, device)
        logger.info(f"Registered DEPLOYED model: {model_id} v{version}")

    def register_challenger(self, model: nn.Module, model_id: str,
                             version: str, class_names: list,
                             device: torch.device = torch.device("cpu")):
        self._challenger = ModelVersion(model, model_id, version,
                                         class_names, device)
        logger.info(f"Registered CHALLENGER model: {model_id} v{version}")

    @property
    def deployed(self) -> ModelVersion:
        if self._deployed is None:
            raise RuntimeError("No deployed model registered")
        return self._deployed

    @property
    def challenger(self) -> ModelVersion:
        if self._challenger is None:
            raise RuntimeError("No challenger model registered")
        return self._challenger


# ─────────────────────────────────────────────────────────────────────────────
# Disagreement Scorer
# ─────────────────────────────────────────────────────────────────────────────

class DisagreementScorer:
    """
    Scores disagreement severity between two model predictions.

    Severity logic (mirrors Tesla's internal validation logic):
      CRITICAL  → different class AND either involves safety-critical classes
                  (e.g., pedestrian, stop sign) OR JS divergence > threshold
      MODERATE  → different class, not safety-critical
      MINOR     → same class but |confidence gap| > 0.15
      AGREEMENT → same class, confidence gap < 0.15
    """

    def __init__(
        self,
        safety_critical_classes: set = None,
        critical_js_threshold: float = 0.4,
        minor_conf_threshold: float = 0.15,
    ):
        # Classes where disagreement is safety-critical
        self.safety_critical = safety_critical_classes or {
            "pedestrian", "cyclist", "stop_sign", "red_light",
            "emergency_vehicle", "construction_zone"
        }
        self.critical_js_threshold = critical_js_threshold
        self.minor_conf_threshold = minor_conf_threshold

    @staticmethod
    def kl_divergence(p: np.ndarray, q: np.ndarray, eps: float = 1e-8) -> float:
        p = np.clip(p, eps, 1.0)
        q = np.clip(q, eps, 1.0)
        return float(np.sum(p * np.log(p / q)))

    @staticmethod
    def js_divergence(p: np.ndarray, q: np.ndarray) -> float:
        m = 0.5 * (p + q)
        return float(0.5 * DisagreementScorer.kl_divergence(p, m) +
                     0.5 * DisagreementScorer.kl_divergence(q, m))

    def score(
        self,
        deployed: ModelPrediction,
        challenger: ModelPrediction,
        input_hash: str,
        sample_id: Optional[str] = None,
        scene_context: Optional[dict] = None,
    ) -> DisagreementEvent:
        class_match = deployed.class_id == challenger.class_id
        conf_delta = abs(deployed.confidence - challenger.confidence)
        kl_div = self.kl_divergence(deployed.logits, challenger.logits)
        js_div = self.js_divergence(deployed.logits, challenger.logits)

        # Severity determination
        if not class_match:
            involved_classes = {deployed.class_name, challenger.class_name}
            is_safety = bool(involved_classes & self.safety_critical)
            if is_safety or js_div > self.critical_js_threshold:
                severity = DisagreementSeverity.CRITICAL
            else:
                severity = DisagreementSeverity.MODERATE
        elif conf_delta > self.minor_conf_threshold:
            severity = DisagreementSeverity.MINOR
        else:
            severity = DisagreementSeverity.AGREEMENT

        return DisagreementEvent(
            event_id=str(uuid.uuid4()),
            severity=severity,
            deployed=deployed,
            challenger=challenger,
            class_match=class_match,
            confidence_delta=conf_delta,
            kl_divergence=kl_div,
            js_divergence=js_div,
            input_hash=input_hash,
            sample_id=sample_id,
            scene_context=scene_context,
        )


# ─────────────────────────────────────────────────────────────────────────────
# Shadow Engine
# ─────────────────────────────────────────────────────────────────────────────

class ShadowEngine:
    """
    Core shadow mode engine.

    For each input:
      1. Run deployed model  → prediction_D
      2. Run challenger model → prediction_C   (in parallel)
      3. Score disagreement
      4. Log event

    Key constraint: challenger runs asynchronously and NEVER blocks
    the deployed model's output (latency invariance).
    """

    def __init__(
        self,
        registry: ModelRegistry,
        scorer: DisagreementScorer,
        event_callbacks: list = None,
        max_workers: int = 2,
    ):
        self.registry = registry
        self.scorer = scorer
        self.callbacks = event_callbacks or []
        self.executor = ThreadPoolExecutor(max_workers=max_workers)

        # Running statistics
        self._stats = {
            "total": 0,
            "critical": 0,
            "moderate": 0,
            "minor": 0,
            "agreement": 0,
        }

    def process(
        self,
        x: torch.Tensor,
        sample_id: Optional[str] = None,
        scene_context: Optional[dict] = None,
        blocking: bool = True,
    ) -> ModelPrediction:
        """
        Process one input sample through shadow mode.

        Args:
            x:             Input tensor (1, ...)
            sample_id:     Optional identifier for this sample
            scene_context: Optional metadata (weather, speed, location, etc.)
            blocking:      If True, wait for challenger and log disagreement
                           If False, submit challenger async (non-blocking)

        Returns:
            deployed_pred: The deployed model's prediction (always returned immediately)
        """
        input_hash = str(hash(x.numpy().tobytes()))

        # Always run deployed model synchronously
        deployed_pred = self.registry.deployed.predict(x)

        # Run challenger
        if blocking:
            challenger_pred = self.registry.challenger.predict(x)
            event = self.scorer.score(
                deployed_pred, challenger_pred,
                input_hash, sample_id, scene_context
            )
            self._record_event(event)
        else:
            # Fire-and-forget: challenger runs in background thread
            future = self.executor.submit(
                self._async_shadow_run,
                x, deployed_pred, input_hash, sample_id, scene_context
            )

        return deployed_pred

    def _async_shadow_run(self, x, deployed_pred, input_hash,
                          sample_id, scene_context):
        try:
            challenger_pred = self.registry.challenger.predict(x)
            event = self.scorer.score(
                deployed_pred, challenger_pred,
                input_hash, sample_id, scene_context
            )
            self._record_event(event)
        except Exception as e:
            logger.error(f"Shadow run failed: {e}")

    def _record_event(self, event: DisagreementEvent):
        self._stats["total"] += 1
        self._stats[event.severity.value] += 1

        # Fire all registered callbacks
        for cb in self.callbacks:
            try:
                cb(event)
            except Exception as e:
                logger.warning(f"Callback failed: {e}")

    @property
    def stats(self) -> dict:
        s = self._stats.copy()
        if s["total"] > 0:
            s["disagreement_rate"] = (
                (s["critical"] + s["moderate"]) / s["total"]
            )
            s["critical_rate"] = s["critical"] / s["total"]
        else:
            s["disagreement_rate"] = 0.0
            s["critical_rate"] = 0.0
        return s

    def summary(self) -> str:
        s = self.stats
        lines = [
            "=" * 50,
            "Shadow Mode Summary",
            "=" * 50,
            f"Total samples:       {s['total']:,}",
            f"Agreements:          {s['agreement']:,}",
            f"Minor disagreements: {s['minor']:,}",
            f"Moderate:            {s['moderate']:,}",
            f"Critical:            {s['critical']:,}",
            f"Disagreement rate:   {s.get('disagreement_rate', 0)*100:.1f}%",
            f"Critical rate:       {s.get('critical_rate', 0)*100:.2f}%",
            "=" * 50,
        ]
        return "\n".join(lines)

    def should_promote_challenger(
        self,
        min_samples: int = 1000,
        max_critical_rate: float = 0.005,  # <0.5% critical disagreement
        max_disagreement_rate: float = 0.05,
    ) -> tuple[bool, str]:
        """
        Automated promotion recommendation.
        Returns (should_promote, reason).
        """
        s = self.stats
        if s["total"] < min_samples:
            return False, f"Insufficient samples: {s['total']} < {min_samples}"

        if s.get("critical_rate", 1.0) > max_critical_rate:
            return False, (f"Critical rate too high: "
                           f"{s['critical_rate']*100:.2f}% > "
                           f"{max_critical_rate*100:.2f}%")

        if s.get("disagreement_rate", 1.0) > max_disagreement_rate:
            return False, (f"Disagreement rate too high: "
                           f"{s['disagreement_rate']*100:.1f}% > "
                           f"{max_disagreement_rate*100:.1f}%")

        return True, "Challenger meets all promotion criteria ✓"

    def shutdown(self):
        self.executor.shutdown(wait=True)
