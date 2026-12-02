---
trigger: always_on
description: Default language and human-facing communication rules for AIL.
---

# Communication Rules

## Human-facing language

- 默认使用简体中文与项目负责人交流。
- 使用简体中文撰写任务计划、研发进展、技术分析、问题说明、架构决策和阶段审阅回执。
- Coordinator 应将 Worker 和 Reviewer 的关键结论汇总为中文。
- 技术术语首次出现时可使用中英文对照，后续使用统一术语。
- 保留 API、类名、函数名、文件路径、编译器 Pass、错误码和硬件原语的原始英文名称。
- 除非项目负责人明确要求，不输出重复的中英文双语报告。

## Source code and evidence

- 代码标识符、代码注释、Docstring 和 Git Commit Message 使用英文。
- 保留编译器日志、测试日志、命令输出及原始错误信息，不翻译或修改原始证据。
- 对重要英文错误信息提供中文解释。
- 保留 PASS、FAIL、NOT_RUN、BLOCKED、PARTIAL、READY_FOR_REVIEW 和 ACCEPTED 等状态值。

## Review communication

- 先报告结论，再说明证据、风险和待决策事项。
- 区分已验证事实、技术推断及后续建议。
- 不将研究假设描述为已实现功能。
- 人工决策请求应说明背景、可选方案、推荐方案和影响。
- 除非负责人要求，不输出完整 Agent 内部交流记录。
