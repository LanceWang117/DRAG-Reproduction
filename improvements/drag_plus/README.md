# DRAG Plus Implementation

This package contains the internal DRAG framework and its supporting modules. The selected configuration enables requirements 06 and 07; other experimental paths remain disabled.

The detailed architecture documentation is maintained in [improvements/README.md](../README.md):

- **Section 1:** selected configuration and enabled features.
- **Section 2:** evaluation entry point, adapter and pipeline call chain.
- **Sections 3–4:** query/answer execution and requirement 06/07 integration.
- **Section 5:** subdirectory and root-module responsibilities.
- **Section 6:** requirement IDs, implementation locations and activation status.
- **Section 7:** external routing and offline tests.

The implementation uses shared generator and retriever interfaces. The formal execution entry point is `scripts/run_evaluation.py` at the project root.
