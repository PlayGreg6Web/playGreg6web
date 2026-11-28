Read and follow [AGENTS.md](./AGENTS.md) first — including the Hard Rules, **Architecture, Modularity & Anti-Regression Rules**, Start-Here Playbook, Cross-Contributor Communication guidelines, [docs/END_GOAL.md](./docs/END_GOAL.md), and [docs/WORKSTREAMS.md](./docs/WORKSTREAMS.md).

Keep code in small, single-purpose modules (rather than growing monoliths), preserve 100% lossless visual/audio quality and cross-GPU WebGPU/Dawn compatibility, keep hot paths zero-alloc with bounded caches, and run all required verification gates before merging.

Proactively post sanitized findings, blockers, boot/test metrics, and cross-track contract proposals on the relevant GitHub Issues and PRs so other contributors and agents can coordinate effectively.
