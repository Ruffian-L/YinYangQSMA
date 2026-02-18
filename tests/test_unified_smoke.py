"""
Smoke test for the unified TDA-Niodoo algorithm.
Runs a handful of episodes to verify no crashes.
"""

import sys
import os

# Add src to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../src')))

import argparse
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# Prevent plots from saving during test
_original_savefig = plt.savefig
plt.savefig = lambda *args, **kwargs: None

import main_unified


def test_unified_smoke():
    """Run 5 episodes with all subsystems enabled — verify no crashes."""
    print("=== Unified Smoke Test (all subsystems) ===")

    main_unified.SAVE_PLOTS = False
    main_unified.TOTAL_EPISODES = 5

    args = argparse.Namespace(
        no_seed=True,  # Skip seeding for speed (requires 100 physics eps)
        no_tda=False,
        no_niodoo=False,
        no_splat=False,
        episodes=5,
        render=False,
    )

    try:
        wins = main_unified.run_unified(args)
        print(f"  Completed 5 episodes, {wins} wins.")
    except Exception as e:
        print(f"  FAILED: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

    # Verify JSONL log was created
    log_dir = "logs"
    if os.path.isdir(log_dir):
        logs = [f for f in os.listdir(log_dir) if f.startswith("unified_")]
        if logs:
            latest = sorted(logs)[-1]
            path = os.path.join(log_dir, latest)
            with open(path) as f:
                lines = f.readlines()
            assert len(lines) >= 2, f"JSONL too short: {len(lines)} lines"
            # Verify parseable
            for line in lines:
                data = json.loads(line)
                assert "_type" in data
                assert "_timestamp" in data
            print(f"  JSONL OK: {path} ({len(lines)} entries)")
        else:
            print("  WARNING: No unified JSONL log found")
    else:
        print("  WARNING: logs/ directory not found")

    print("✅ Unified smoke test passed")


def test_vanilla_smoke():
    """Run with all subsystems disabled — verify vanilla Q-SMA works."""
    print("\n=== Vanilla Smoke Test (no subsystems) ===")

    main_unified.SAVE_PLOTS = False
    main_unified.TOTAL_EPISODES = 3

    args = argparse.Namespace(
        no_seed=True,
        no_tda=True,
        no_niodoo=True,
        no_splat=True,
        episodes=3,
        render=False,
    )

    try:
        wins = main_unified.run_unified(args)
        print(f"  Completed 3 episodes, {wins} wins.")
    except Exception as e:
        print(f"  FAILED: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

    print("✅ Vanilla smoke test passed")


def test_seeded_smoke():
    """Run with physics seeding enabled (short run) to verify injection."""
    print("\n=== Seeded Smoke Test (Physics Instincts) ===")

    main_unified.SAVE_PLOTS = False
    main_unified.TOTAL_EPISODES = 2
    main_unified.SEED_EPISODES = 5  # Short seed phase

    args = argparse.Namespace(
        no_seed=False,  # Enable seeding
        no_tda=False,
        no_niodoo=False,
        no_splat=False,
        episodes=2,
        render=False,
    )

    try:
        wins = main_unified.run_unified(args)
        print(f"  Completed 2 seeded episodes, {wins} wins.")
    except Exception as e:
        print(f"  FAILED: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

    print("✅ Seeded smoke test passed")


if __name__ == "__main__":
    test_unified_smoke()
    test_vanilla_smoke()
    test_seeded_smoke()
    print("\n🎉 All smoke tests passed!")
