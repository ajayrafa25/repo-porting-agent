# lightning-mmengine Porting Agent

Design for a LangGraph agent that ports open-source deep-learning repos to the [lightning-mmengine](https://github.com/ajayrafa25/lightning-mmengine) pattern (PyTorch Lightning as orchestrator + MMEngine as config/registry).

**Status:** design only — not built yet.

See [DESIGN.md](./DESIGN.md) for the full architecture: ingest → analyze → generate → verify → report, with a PortPlan IR and bounded verify→repair loop.
