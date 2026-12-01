---
trigger: always_on
---
# Engineering contract

- Hardware facts, model semantics and approved contracts take precedence over implementation convenience. Report conflicts instead of silently changing a contract.
- Keep one active inference path in the current milestone. PyPTO is the only active computation backend in P0. Reuse Simpler, PyPTO Lib and licensed upstream components. External inference engines are independent references, not the AIL executor.
- Use a directed dependency graph: semantic contracts have no backend dependency; backends implement contracts; the request runtime depends on runner contracts; collaboration depends on runtime contracts; serving composes the implementations. No reverse imports or cycles. Do not create layers without current consumers.
- Keep model-specific semantics in model definitions. Generic scheduler and compiler decisions use shapes, layouts, capabilities and state effects, not model or operator names. Operator dispatch in an actual model or kernel registry is legitimate; case-specific bypasses in generic algorithms are not.
- Keep one source of truth for each config, weight mapping, ownership rule and build key. Do not duplicate helpers or use dynamic signature probes to hide incompatible dependencies.
- Keep PyPTO programs, DeviceTensor and compiler-specific types inside the backend. Share mathematical contracts and independent tests across future backends. Do not build a unified DSL, speculative TLA adapter or second execution runtime.
- Implement only the approved milestone. Each new production component needs a reachable consumer. Prefer direct typed code, small functions, explicit errors and ownership. Avoid Any, cast and type-ignore workarounds in new AIL code; justify exceptions at foreign API boundaries. Use 100 columns where practical and concise docstrings. Comments explain non-obvious constraints, not task history. Follow upstream style in upstream patches.
- Keep device IDs, personal absolute paths, secrets and weights outside tracked source. Use configuration. Record upstream revisions, licences and patches. Delete dead code introduced by the change. Update the design section that defines the contract when an approved contract changes.
