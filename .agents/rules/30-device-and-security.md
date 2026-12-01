---
trigger: always_on
---
# Device and security boundaries

- Use only authorized devices and approved agent environments. Do not expose internal source, nonpublic hardware details, CANN packages, weights, credentials, logs or traces to external agents or services without explicit authorization. If authorization is uncertain, stop before accessing restricted material. Sanitize review receipts.
- Do not use sudo, upgrade shared CANN or drivers, alter global configuration, terminate other users' jobs, or download large weights without approval. Install allowed dependencies in isolated user paths outside the repository. Do not copy secrets into prompts, configs or Git.
- Identify the real PR/DT device and compatible PyPTO stack. Do not mix CANN Tensor/Pro and hw-native-sys APIs. Pin verified compatible revisions; unknown versions remain unknown. Record PR and DT independently.
- The coordinator assigns one test owner per authorized physical device. Serialize correctness and performance tests on that device unless testing concurrency deliberately. Use explicit timeouts and clean up owned processes. Do not treat an occupied device as permission to terminate a job or switch to an unapproved device.
- Keep weights and state resident when the actual API permits. Each allocation has one physical owner. Release only after completion. Failed in-place state updates invalidate affected sessions; rollback requires an implemented recovery mechanism. Cross-runtime addresses are not proof of interoperable ownership or memory visibility.
- P0 uses zero Modal compute. Future Modal jobs require approval and budget verification (30 USD monthly maximum including CPU and memory, with a planned 24 USD allocation). Do not transfer proprietary materials to Modal.
