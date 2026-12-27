"""
Maxxine Chess AI - Main Deployment Orchestrator
================================================

Runs the complete recursive self-improvement pipeline:
1. Bulk train on grandmaster data (11,117+ examples)
2. Recursive self-improvement against bot ladder
3. Bulk retraining after each level
4. Deploy for human play once bot victories are proven

No human credentials needed - Maxxine improves entirely through
bot-vs-bot combat and self-play.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any


def run_full_pipeline(
    iterations: int = 3,
    games_per_level: int = 15,
    win_threshold_pct: float = 0.6,
) -> dict[str, Any]:
    """Run the complete Maxxine self-improvement pipeline."""

    maxxine_root = Path(__file__).resolve().parents[3]
    sys.path.insert(0, str(maxxine_root / "src"))

    from chess.training.bulk_trainer import BulkTrainer, BulkTrainingConfig
    from chess.training.self_improvement import (
        RecursiveSelfImprovement, SelfImprovementConfig,
    )

    print("=" * 70)
    print("MAXXINE CHESS AI - FULL SELF-IMPROVEMENT PIPELINE")
    print("=" * 70)
    print()
    print("Strategy: Recursive self-improvement through bot-vs-bot combat")
    print("No human credentials required")
    print()

    # Phase 1: Bulk training on grandmaster data
    print("\n" + "=" * 70)
    print("PHASE 1: BULK TRAINING ON GRANDMASTER DATA")
    print("=" * 70)

    bulk_config = BulkTrainingConfig(
        iterations=iterations,
        gm_games_limit=20000,
        selfplay_games_per_iteration=100,
        bot_arena_games=200,
        neural_epochs=5,
        neural_batch_size=256,
    )

    bulk_trainer = BulkTrainer(bulk_config)
    bulk_results = bulk_trainer.run_bulk_training()

    # Phase 2: Recursive self-improvement against bot ladder
    print("\n" + "=" * 70)
    print("PHASE 2: RECURSIVE SELF-IMPROVEMENT vs BOT LADDER")
    print("=" * 70)

    improvement_config = SelfImprovementConfig(
        games_per_level=games_per_level,
        win_threshold_pct=win_threshold_pct,
        min_games_for_advance=5,
        engine_depth_start=3,
        engine_depth_max=8,
        neural_retrain_every_level=True,
        save_checkpoint_every_level=True,
    )

    improver = RecursiveSelfImprovement(improvement_config)
    improvement_result = improver.run_self_improvement()

    # Phase 3: Final bulk training with all accumulated data
    print("\n" + "=" * 70)
    print("PHASE 3: FINAL BULK TRAINING ON ALL ACCUMULATED DATA")
    print("=" * 70)

    final_bulk = BulkTrainer(
        BulkTrainingConfig(
            iterations=2,
            gm_games_limit=30000,
            selfplay_games_per_iteration=200,
            bot_arena_games=300,
            neural_epochs=8,
        )
    )
    final_bulk_results = final_bulk.run_bulk_training()

    # Final summary
    print("\n" + "=" * 70)
    print("MAXXINE SELF-IMPROVEMENT PIPELINE - COMPLETE")
    print("=" * 70)

    print(f"\nPhase 1 - Bulk Training:")
    print(f"  Iterations: {len(bulk_results)}")
    print(f"  Final val_loss: {bulk_results[-1].val_loss:.6f}")

    print(f"\nPhase 2 - Bot Ladder:")
    print(f"  Levels completed: {improvement_result['levels_completed']}/"
          f"{improvement_result['total_levels']}")
    print(f"  Total games: {improvement_result['total_games']}")
    print(f"  Overall win rate: {improvement_result['overall_win_rate']:.1%}")
    print(f"  All bot levels beaten: {improvement_result['all_levels_beaten']}")

    print(f"\nPhase 3 - Final Bulk Training:")
    print(f"  Iterations: {len(final_bulk_results)}")
    print(f"  Final val_loss: {final_bulk_results[-1].val_loss:.6f}")

    print(f"\n>>> MAXXINE STATUS: "
          f"{'READY FOR HUMAN PLAY' if improvement_result['all_levels_beaten'] else 'NEEDS MORE TRAINING'} <<<")

    return {
        "phase1_bulk_training": [
            {
                "iteration": r.iteration,
                "total_examples": r.total_examples,
                "val_loss": r.val_loss,
                "model_path": r.model_path,
            }
            for r in bulk_results
        ],
        "phase2_self_improvement": improvement_result,
        "phase3_final_bulk_training": [
            {
                "iteration": r.iteration,
                "total_examples": r.total_examples,
                "val_loss": r.val_loss,
                "model_path": r.model_path,
            }
            for r in final_bulk_results
        ],
        "ready_for_human_play": improvement_result["all_levels_beaten"],
    }


if __name__ == "__main__":
    import json as _json

    result = run_full_pipeline()
    print(_json.dumps(result, indent=2))
