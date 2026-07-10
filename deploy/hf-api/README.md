---
title: FraudGuard API
emoji: 🛡️
colorFrom: indigo
colorTo: blue
sdk: docker
app_port: 8000
pinned: false
---

# FraudGuard scoring API

FastAPI service that scores a single PaySim-style transaction for fraud with a
heterogeneous Graph Attention Network (dynamic node insertion at inference).

**Endpoints**
- `GET /health` — service status + the deployed checkpoint's validation PR-AUC.
- `POST /score` — fraud probability for one raw transaction (see `/docs`).
- `/docs` — interactive Swagger UI.

**Note:** free Spaces sleep after inactivity. The first request after a sleep
takes ~30 s while the model graph (~700 MB RAM) loads; subsequent requests are
fast.

Source: https://github.com/Swayam020/fraudguard
