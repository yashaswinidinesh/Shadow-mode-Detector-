# Shadow Mode Disagreement Detection System

> **Validates new ML model versions against production by running them in parallel — inspired by Tesla's Shadow Mode deployment methodology for Autopilot.**

![Python](https://img.shields.io/badge/Python-3.10+-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.1+-orange)
![Streamlit](https://img.shields.io/badge/Streamlit-1.29+-red)
![License](https://img.shields.io/badge/License-MIT-green)

---

## Overview

Shadow Mode is how Tesla safely validates new Autopilot versions before they ever affect a vehicle:

1. **Deployed model** makes the actual driving decision
2. **Challenger model** runs silently in parallel on the same input
3. Every disagreement is **logged, scored, and analyzed**
4. If the challenger's critical disagreement rate stays below threshold → **promote to production**

This project implements the full shadow mode pipeline for autonomous driving perception models.

---

## Architecture

```
Input Frame (B, C, H, W)
         │
         ├──────────────────────┐
         │                      │
         ▼                      ▼
┌─────────────────┐   ┌──────────────────┐
│  DEPLOYED MODEL │   │ CHALLENGER MODEL  │  ← runs silently
│  (production)   │   │ (shadow mode)     │    never affects car
└────────┬────────┘   └────────┬─────────┘
         │                     │
         ▼                     ▼
  pred_D, conf_D         pred_C, conf_C
         │                     │
         └──────────┬──────────┘
                    ▼
         ┌──────────────────┐
         │ DisagreementScorer│
         │                  │
         │ • Class match?   │
         │ • JS-Divergence  │
         │ • KL-Divergence  │
         │ • Safety class?  │
         └────────┬─────────┘
                  │
         ┌────────▼─────────┐
         │ Severity Rating  │
         │                  │
         │ CRITICAL ← most dangerous
         │ MODERATE         │
         │ MINOR            │
         │ AGREEMENT        │
         └────────┬─────────┘
                  │
         ┌────────▼─────────┐
         │  EventStore      │  SQLite persistence
         │  (SQLite)        │  + offline analytics
         └──────────────────┘
```

---

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run the full demo
python src/demo.py

# 3. Launch real-time monitoring dashboard
streamlit run dashboard/app.py
```

---

## Key Features

### DisagreementScorer
Classifies each disagreement by severity:

| Severity | Trigger Condition |
|----------|------------------|
| **CRITICAL** | Different class + involves safety-critical classes (pedestrian, cyclist, stop sign) OR JS-divergence > 0.35 |
| **MODERATE** | Different class, non-safety-critical |
| **MINOR** | Same class, confidence gap > 15% |
| **AGREEMENT** | Same class, low confidence gap |

### Automated Promotion Decision
```python
should_promote, reason = engine.should_promote_challenger(
    min_samples=10_000,
    max_critical_rate=0.005,       # <0.5% critical disagreements
    max_disagreement_rate=0.05,    # <5% total disagreements
)
```

### Real-Time Dashboard
- Live disagreement rate chart over time
- Class confusion heatmap (which class pairs disagree most?)
- Critical event table with JS-divergence scores
- Promotion recommendation banner

### Analytics Reports
```python
analytics.confusion_between_models()   # which class pairs cause most disagreements
analytics.critical_event_hotspots()    # highest-severity transitions
analytics.promotion_report()           # full go/no-go assessment
```

---

## Extending to Real Models

Replace the toy `DeployedModel` and `ChallengerModel` with your real models:

```python
from my_models import AutopilotV11, AutopilotV12Beta

registry.register_deployed(
    AutopilotV11.load_checkpoint("checkpoints/v11.4.2.pth"),
    model_id="autopilot-perception",
    version="v11.4.2",
    class_names=CLASS_NAMES,
    device=torch.device("cuda"),
)

registry.register_challenger(
    AutopilotV12Beta.load_checkpoint("checkpoints/v12.0.0-beta.pth"),
    model_id="autopilot-perception",
    version="v12.0.0-beta",
    class_names=CLASS_NAMES,
    device=torch.device("cuda"),
)

# Process a frame
deployed_pred = engine.process(frame_tensor, blocking=False)
# ↑ Challenger runs async, never adds latency to deployed path
```

---

## Results (Demo Run — 500 samples)

```
Total evaluated:     500
Agreements:          362 (72.4%)
Minor:                74 (14.8%)
Moderate:             44 (8.8%)
Critical:             20 (4.0%)
Disagreement rate:   12.8%
Critical rate:        4.0%

Recommendation: DO NOT PROMOTE — critical rate 4.0% exceeds 0.5% threshold
```

---

## Project Structure

```
shadow-mode-detector/
├── src/
│   ├── engine.py      # ShadowEngine, ModelRegistry, DisagreementScorer
│   ├── analytics.py   # EventStore (SQLite), ShadowAnalytics
│   └── demo.py        # Full integration demo
├── dashboard/
│   └── app.py         # Streamlit real-time dashboard
├── configs/
├── requirements.txt
└── README.md
```

---

## Why This Matters for Tesla

Tesla runs shadow mode on millions of real-world driving miles before any Autopilot update reaches production. This system replicates the **exact validation methodology**:

- Non-blocking challenger execution (never adds latency to production path)
- Safety-class-aware severity scoring
- Automated promotion gate with configurable thresholds
- SQLite persistence for fleet-scale offline analysis

---

## Author

**Yashaswini Dinesh** | MS Software Engineering, SJSU  
[LinkedIn](https://linkedin.com/in/yashaswini-dinesh-roopa) | [GitHub](https://github.com/yashaswini-dinesh)
