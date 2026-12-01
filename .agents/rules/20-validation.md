---
trigger: always_on
---
# Correctness and evidence

- Specify expected behavior and an independent oracle before implementation. Fix seeds, inputs and dtype-specific tolerances before comparing results. The oracle must not call the implementation under test. Preserve failing cases and test boundaries.
- Run CPU tests without NPU dependencies where possible. Run real-device tests for device claims. Include aligned and boundary shapes supported by the contract, nonzero initial state, repeated execution, reset and state isolation. The implementation must reject unsupported shapes explicitly or the author must document them as outside the contract.
- Do not substitute mocks, simulator results, upstream test results or an external model executor for AIL real-device results. Label each environment. Never invent numbers, logs or test outcomes. Distinguish infrastructure failure from numerical or compilation failure.
- Record source revision, dirty state, target, versions, device ID, precision, input shape, seed, actual error, tolerance, exit status and raw evidence path. Keep large traces out of Git. Revalidate affected tests after semantic changes.
- Benchmark matched mathematical work, precision, layout and timing boundaries. Separate compile, initialization, transfer and steady-state execution. Synchronize completion for timing. Report warmup, repeats, median and variability. Never infer speedup from an unmatched baseline.
- Prove residency with actual allocation/copy evidence; repeated correct output alone is insufficient. Prove HBG resident execution with the selected path and device evidence, not merely a compiled binary or one Host launch. Distinguish M0/M1/M2/M3. Unavailable metrics are NOT_RUN, not estimated values.
- Use existing test and lint tools. Add a mechanical check only to catch a recurring, concrete defect; do not implement a generic gate framework or duplicate a compiler verifier.
