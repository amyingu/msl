# Codex Instructions

## Communication

- 所有解释、计划、问题、总结使用中文。
- 命令、代码、路径、配置字段、错误信息保持原文。
- 修改任何文件前必须说明：修改文件、修改原因、影响范围。
- 不确定时先问；不自行改变实验设计；不做无关大规模重构。
- 实验 python 环境使用 conda 环境 `msl`。缺少包时暂停，等安装完成后再继续。
- 目录用途与可否引用见 `STATUS.md`。不要把 `oldCode/`、`local/old-results/`、已撤回的 D2D 表当正式结果。

## Coding And Validation

- 优先最小修改，保持现有接口和结构。
- 不引入未经验证的新依赖。
- 修改代码后至少执行 compile/import check。

## Git

禁止自动执行 `git commit`、`git push`、`git reset`、`git checkout`。
允许查看 `git status`、`git diff`、`git log`。
