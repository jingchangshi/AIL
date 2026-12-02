---
trigger: always_on
---
# Device and security boundaries

- Use only authorized devices and approved agent environments. Do not expose internal source, nonpublic hardware details, CANN packages, weights, credentials, logs or traces to external agents or services without explicit authorization. If authorization is uncertain, stop before accessing restricted material. Sanitize review receipts.
- Do not use sudo, upgrade shared CANN or drivers, alter global configuration, terminate other users' jobs, or download large weights without approval. Install allowed dependencies in isolated user paths outside the repository. Do not copy secrets into prompts, configs or Git.
- Identify the real PR/DT device and compatible PyPTO stack. Ascend950 PR is the primary R&D and acceptance target; Ascend950 DT is an optional, non-blocking validation extension (PR results never substitute for DT). Do not mix CANN Tensor/Pro and hw-native-sys APIs. Pin verified compatible revisions; unknown versions remain unknown. Record PR and DT independently.
- Current physical device authorization boundary: **Ascend950 PR Cards 0, 1, and 2 are authorized** for AIL engineering execution and acceptance (managed via AgentGates `allowed_npu_devices = [0, 1, 2]`, never auto-selecting cards outside the configured authorized pool).
- External **AgentGates** (`ail-npu` adapter, shared `device_runtime`, and `run-pool`) owns machine environment initialization, device leases, health monitoring, process cleanup, and device quarantine/failover across authorized pools. Do not widen AgentGates global device authorization or alter other workspaces' device policies.
- Serialize correctness and performance tests per authorized physical device unless testing concurrency deliberately. Use explicit timeouts and clean up owned processes. Do not treat an occupied or quarantined device as permission to terminate another user's job, trigger an unauthorized device reset, or bypass AgentGates health/occupancy checks.
- Keep weights and state resident when the actual API permits. Each allocation has one physical owner. Release only after completion. Failed in-place state updates invalidate affected sessions; rollback requires an implemented recovery mechanism. Cross-runtime addresses are not proof of interoperable ownership or memory visibility.
- P0 uses zero Modal compute. Future Modal jobs require approval and budget verification (30 USD monthly maximum including CPU and memory, with a planned 24 USD allocation). Do not transfer proprietary materials to Modal.
