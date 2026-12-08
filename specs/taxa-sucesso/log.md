# taxa-sucesso — Log

## 2026-12-08 — Fases 1–3
- Requisitos aprovados pelo usuário em 2026-12-08:
  - critério de sucesso escolhido por mim a pedido dele: Goto = `reached_goals >= 1`, os outros = `"success"`;
  - `num_eval_episodes: 20`;
  - branch a partir da `spec/retomada-treino`.
- Design e tarefas aprovados no mesmo dia.

## 2026-12-08 — T1: branch
- `spec/taxa-sucesso` criada a partir da `spec/retomada-treino` (`28f92ec`), no worktree
  `.claude/worktrees/taxa-sucesso`. Submódulo em `363e19a`.
- Verificação: `git branch --show-current` → `spec/taxa-sucesso`; `git merge-base --is-ancestor ccff5d8 HEAD` → 0.
