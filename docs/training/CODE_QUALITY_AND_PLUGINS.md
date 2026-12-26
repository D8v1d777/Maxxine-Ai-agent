# Maxxine Code Quality Improvements & External Plugins

## Code Quality Fixes Applied

During Maxxine chess engine development, two critical bugs were found and fixed:

### 1. `chess/eval.py` — `_mobility_score` board state corruption

**Bug**: The function mutated `board.side_to_move` directly during search to count the opponent's legal moves. Since this runs inside quiescence search (which recurses deeply), the board state was left corrupted, causing "No king found" errors.

**Fix**: Use `board.copy()` to create a temporary copy before mutating `side_to_move`, leaving the live board unchanged.

```python
# Before (buggy):
saved_side = board.side_to_move
board.side_to_move = color
moves = board.generate_legal_moves()
board.side_to_move = saved_side

# After (fixed):
board_copy = board.copy()
board_copy.side_to_move = color
moves = board_copy.generate_legal_moves()
```

### 2. `chess/search.py` — `quiesce` pseudo-legal move corruption

**Bug**: Quiescence search used `board.generate_moves()` (pseudo-legal moves) instead of `board.generate_legal_moves()`. Pseudo-legal moves can capture kings, leaving the board in an illegal state (no king found).

**Fix**: Changed to `board.generate_legal_moves()` to only consider legal capture/promotion moves.

## External Code Quality Plugins, Skills, and MCPs

Found via GitHub research (agent-reach):

### MCP Servers for AI Agent Code Quality

| Name | URL | Description | Language | License |
|------|-----|-------------|----------|---------|
| **wingbox** | https://github.com/aileron-tech/wingbox | Deterministic local code graph and offline Quality Gates for AI coding agents. 42 gate rules across 9 families in 18 languages. MCP server + skills. Zero LLM calls, nothing leaves your machine. | Python | AGPL-3.0 |
| **Engineering Guardian (master-mcp-conector)** | https://github.com/TEHILLA-O/master-mcp-conector-for-any-agent-coder | MCP server that picks quality and security policies for a project and holds coding agents to evidence-based gates. | Python | MIT |
| **mcp-agentic-context** | https://github.com/FatStinkyPanda/mcp-agentic-context | Semantic code search across 25+ languages, project-scoped persistent memory, warm search daemon, native MCP server, quality gates running repo's toolchain. 76 commands. Offline-first Python. | Python | NOASSERTION |
| **code-intelligence-mcp** | https://github.com/sscba/code-intelligence-mcp | MCP server giving AI agents deep code intelligence via 37 tools: structural search, impact analysis, quality metrics, 10 design-pattern detectors, architectural governance. SQLite knowledge graph via tree-sitter AST parsing. | TypeScript | (none) |
| **forge-ai-toolkit** | https://github.com/cokovali10-sketch/forge-ai-toolkit | Universal dev-automation toolkit: verification conveyor, refactoring & code-quality advisor, self-healing loop, code generators, MCP server. No training, no paid APIs. | Python | MIT |

### Recommendations for Maxxine

1. **wingbox** — Best for offline code quality gates. Zero LLM calls, deterministic analysis. Good for ensuring Maxxine's own code quality before training.

2. **forge-ai-toolkit** — Good for self-healing loops and refactoring advice. Could help Maxxine improve its own code during training.

3. **Engineering Guardian** — Evidence-based quality gates. Could enforce that Maxxine's training data is properly attributed and no fake evidence is used.

### Next Steps for Code Quality Integration

- Add wingbox MCP server to Maxxine's configuration
- Run quality gates on chess engine code before training
- Use forge-ai-toolkit for self-healing improvements during training loop

## Current Maxxine Status

| Component | Status |
|-----------|--------|
| Chess engine (board.py, search.py, eval.py) | ✅ Bugs fixed, working |
| Maxxine agent integration (agent.py, selfplay.py) | ✅ Working |
| PGN training data (TWIC 1676) | ✅ 11,117 examples from 7,262 GM games |
| Self-play training | 🔄 Running (engine bugs fixed) |
| YouTube strategy transcripts | ⏳ Rate-limited by YouTube (~40 min wait) |
| Online play (Lichess bot API) | ✅ Code ready, needs bot token |
| Code quality plugins/MCPs | 📋 Researched, not yet integrated |
