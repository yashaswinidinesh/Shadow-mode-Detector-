"""
Shadow Mode — Full Integration Demo
=====================================
Demonstrates the complete shadow mode pipeline:
  1. Register deployed + challenger models
  2. Stream 1000 samples through the shadow engine
  3. Log all disagreement events
  4. Generate promotion recommendation report

Run:
    python src/demo.py
"""

import time
import logging
import numpy as np
import torch
import torch.nn as nn

from engine import ShadowEngine, ModelRegistry, DisagreementSeverity
from engine import DisagreementScorer, DisagreementEvent
from analytics import EventStore, ShadowAnalytics

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Toy Models (replace with real driving perception models)
# ─────────────────────────────────────────────────────────────────────────────

class DeployedModel(nn.Module):
    """Simulates a stable production model with reliable predictions."""
    def __init__(self, num_classes: int = 7, input_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 256), nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(256, 128), nn.ReLU(),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ChallengerModel(nn.Module):
    """
    Simulates a new model version — slightly different architecture/weights.
    Occasionally disagrees with deployed model (especially on edge cases).
    """
    def __init__(self, num_classes: int = 7, input_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 512), nn.GELU(),
            nn.Dropout(0.05),
            nn.Linear(512, 256), nn.GELU(),
            nn.Linear(256, 64), nn.ReLU(),
            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# ─────────────────────────────────────────────────────────────────────────────
# Callbacks
# ─────────────────────────────────────────────────────────────────────────────

class ConsoleCallback:
    """Prints critical events to console immediately."""
    def __call__(self, event: DisagreementEvent):
        if event.severity == DisagreementSeverity.CRITICAL:
            print(
                f"\n🔴 CRITICAL DISAGREEMENT [{event.event_id[:8]}]\n"
                f"   Deployed:   {event.deployed.class_name} "
                f"({event.deployed.confidence:.2f})\n"
                f"   Challenger: {event.challenger.class_name} "
                f"({event.challenger.confidence:.2f})\n"
                f"   JS-Div: {event.js_divergence:.3f} | "
                f"KL-Div: {event.kl_divergence:.3f}"
            )


class DBCallback:
    """Persists all events to SQLite."""
    def __init__(self, store: EventStore):
        self.store = store

    def __call__(self, event: DisagreementEvent):
        self.store.insert(event)


# ─────────────────────────────────────────────────────────────────────────────
# Main Demo
# ─────────────────────────────────────────────────────────────────────────────

def main():
    NUM_SAMPLES = 500
    NUM_CLASSES = 7
    INPUT_DIM = 128

    CLASS_NAMES = [
        "vehicle", "pedestrian", "cyclist",
        "free_space", "stop_sign", "red_light", "unknown"
    ]

    print("=" * 60)
    print("Tesla Shadow Mode — Integration Demo")
    print("=" * 60)

    # ── Initialize components
    registry = ModelRegistry()
    store = EventStore("data/shadow_events.db")
    analytics = ShadowAnalytics(store)

    scorer = DisagreementScorer(
        safety_critical_classes={"pedestrian", "cyclist", "stop_sign", "red_light"},
        critical_js_threshold=0.35,
    )

    callbacks = [ConsoleCallback(), DBCallback(store)]

    engine = ShadowEngine(
        registry=registry,
        scorer=scorer,
        event_callbacks=callbacks,
        max_workers=2,
    )

    # ── Register models
    deployed = DeployedModel(NUM_CLASSES, INPUT_DIM)
    challenger = ChallengerModel(NUM_CLASSES, INPUT_DIM)

    # Initialize weights differently to simulate model divergence
    torch.manual_seed(42)
    for p in deployed.parameters():
        nn.init.normal_(p, mean=0, std=0.1)
    torch.manual_seed(137)
    for p in challenger.parameters():
        nn.init.normal_(p, mean=0, std=0.12)

    registry.register_deployed(
        deployed, "autopilot-perception", "v11.4.2", CLASS_NAMES
    )
    registry.register_challenger(
        challenger, "autopilot-perception", "v12.0.0-beta", CLASS_NAMES
    )

    # ── Stream samples through shadow engine
    print(f"\nStreaming {NUM_SAMPLES} samples through shadow mode...\n")
    t_start = time.time()

    for i in range(NUM_SAMPLES):
        # Simulate diverse driving inputs
        x = torch.randn(1, INPUT_DIM)

        # Add "edge case" noise occasionally (rare scenarios)
        if i % 50 == 0:
            x += torch.randn(1, INPUT_DIM) * 2.0  # out-of-distribution input

        context = {
            "speed_mph": float(np.random.uniform(0, 75)),
            "weather": np.random.choice(["clear", "rain", "fog", "snow"]),
            "time_of_day": np.random.choice(["day", "dusk", "night"]),
        }

        pred = engine.process(
            x,
            sample_id=f"scene_{i:05d}",
            scene_context=context,
            blocking=True,
        )

        if i % 100 == 0:
            elapsed = time.time() - t_start
            throughput = (i + 1) / elapsed
            print(f"  [{i+1:4d}/{NUM_SAMPLES}] "
                  f"Throughput: {throughput:.0f} samples/s | "
                  f"Last pred: {pred.class_name} ({pred.confidence:.2f})")

    engine.shutdown()

    elapsed_total = time.time() - t_start
    print(f"\nTotal time: {elapsed_total:.1f}s | "
          f"Avg throughput: {NUM_SAMPLES/elapsed_total:.0f} samples/s")

    # ── Print summary
    print("\n" + engine.summary())

    # ── Promotion recommendation
    should_promote, reason = engine.should_promote_challenger(
        min_samples=200, max_critical_rate=0.05
    )
    print(f"\nPromotion Decision: {'✅ PROMOTE' if should_promote else '⛔ HOLD'}")
    print(f"Reason: {reason}")

    # ── Analytics report
    analytics.print_report()

    # ── Top disagreement pairs
    confusion = analytics.confusion_between_models()
    if not confusion.empty:
        print("\nTop disagreement class pairs:")
        print(confusion.head(8).to_string(index=False))

    store.close()


if __name__ == "__main__":
    main()
