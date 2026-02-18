"""
Unified TDA-Niodoo Algorithm — Mountain Car
=============================================
Single entry point combining all 6 subsystems:

  1. QSMA Agent       — Q-table + Flux viscosity + Splat reflexes
  2. TDA              — TopologicalBrain with resonance filter
  3. Splat Memory     — Gaussian pain/pleasure reflexes (inside agent)
  4. DaydreamWatcher  — Background Flux sculpting (inside agent)
  5. Niodoo Memory    — Graph persistence with flinch-tagging
  6. InstinctSeeder   — Physics bootstrap (optional Phase 0)

CLI flags:
  --no-seed    Disable physics instinct seeding (Phase 0)
  --no-tda     Disable TDA metacognition
  --no-niodoo  Disable Niodoo graph memory
  --no-splat   Disable splat reflex in act()
  --episodes N Number of training episodes (default: 2000)
  --render     Show Gymnasium visual

Results: JSONL telemetry in logs/, 4-panel PNG diagnostic plot.
"""

import gymnasium as gym
import numpy as np
import json
import os
import argparse
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from datetime import datetime

from steering import SteeringController
from tda import TopologicalBrain
from agent import QSMA_Agent
from niodoo import NiodooMemory
from bridge import InstinctSeeder

# ── CONFIGURATION ────────────────────────────────────────────────────────────

TOTAL_EPISODES = 2000
TDA_INTERVAL = 5          # TDA analysis every N episodes
DREAM_INTERVAL = 10       # Dream replay every N episodes
NIODOO_TAG_INTERVAL = 25   # Flinch-tag every N steps (was 5 — too many nodes)
NIODOO_PRUNE_INTERVAL = 50  # Graph curation every N episodes
SEED_EPISODES = 100       # Physics episodes for instinct seeding
INSTINCT_WEIGHT = 0.5     # How much physics knowledge to inject (was 0.3)
SAVE_PLOTS = True

RUN_TIMESTAMP = datetime.now().strftime('%Y-%m-%d_%H%M%S')


# ── TELEMETRY ────────────────────────────────────────────────────────────────

class UnifiedTelemetry:
    """Structured JSONL logger for the unified algorithm."""

    def __init__(self, config, log_dir="logs"):
        os.makedirs(log_dir, exist_ok=True)
        self.path = os.path.join(log_dir, f"unified_{RUN_TIMESTAMP}.jsonl")
        self.file = open(self.path, 'w')
        self._log({"_type": "session_start", "config": config})

    def log_episode(self, data):
        self._log({"_type": "episode", **data})

    def log_event(self, event_type, detail):
        self._log({"_type": event_type, **detail})

    def finalize(self, stats):
        self._log({"_type": "session_complete", **stats})
        self.file.close()

    def _log(self, data):
        data["_timestamp"] = datetime.now().isoformat()
        self.file.write(json.dumps(data, default=str) + "\n")


# ── MAIN EXPERIMENT ──────────────────────────────────────────────────────────

def run_unified(args):
    """Run the unified TDA-Niodoo algorithm."""

    total_episodes = args.episodes
    use_seed = not args.no_seed
    use_tda = not args.no_tda
    use_niodoo = not args.no_niodoo
    use_splat = not args.no_splat

    render_mode = 'human' if args.render else None
    env = gym.make('MountainCar-v0', render_mode=render_mode)

    # ── Build the system ──
    ctrl = SteeringController()
    brain = TopologicalBrain(ctrl)
    agent = QSMA_Agent(use_splat_reflex=use_splat)
    memory = NiodooMemory(beta_threshold=0.4) if use_niodoo else None

    # Config dict for telemetry
    config = {
        "total_episodes": total_episodes,
        "use_seed": use_seed,
        "use_tda": use_tda,
        "use_niodoo": use_niodoo,
        "use_splat": use_splat,
        "tda_interval": TDA_INTERVAL,
        "dream_interval": DREAM_INTERVAL,
        "niodoo_tag_interval": NIODOO_TAG_INTERVAL,
        "seed_episodes": SEED_EPISODES if use_seed else 0,
        "instinct_weight": INSTINCT_WEIGHT if use_seed else 0,
    }
    telemetry = UnifiedTelemetry(config)

    # ── Header ──
    flags = []
    if use_seed: flags.append("Seed")
    if use_tda: flags.append("TDA")
    if use_niodoo: flags.append("Niodoo")
    if use_splat: flags.append("Splat")
    flag_str = " + ".join(flags) if flags else "Vanilla Q-SMA"

    print("=" * 70)
    print(f"  UNIFIED TDA-NIODOO ALGORITHM")
    print(f"  Subsystems: {flag_str}")
    print(f"  Episodes: {total_episodes}")
    print("=" * 70)

    # ── Phase 0: Instinct Seeding (optional) ─────────────────────────────
    if use_seed:
        print("\n[PHASE 0] Physics instinct seeding...")
        seeder = InstinctSeeder(
            num_seed_episodes=SEED_EPISODES,
            instinct_weight=INSTINCT_WEIGHT
        )
        seeder.generate_seeds(agent)
        print()

    # ── Training Loop ────────────────────────────────────────────────────
    success_count = 0
    max_positions = []
    first_success_ep = None
    tda_events = []
    splat_counts = []
    step_counts = []

    for episode in range(total_episodes):
        state, _ = env.reset()
        done = False
        steps = 0
        max_pos = -1.2
        prev_node_id = None
        won = False

        # Sync agent with steering controller
        agent.sync(ctrl)
        beta = max(0.1, 1.5 * (0.995 ** episode))
        agent.params['beta'] = beta

        while not done and steps < 500:
            # ── ACT (Q + Flux ease + Curiosity + SplatReflex) ──
            action = agent.act(state)

            next_state, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated

            # ── Track win BEFORE auto-reset corrupts next_state ──
            # Gymnasium 1.0+ auto-resets: next_state becomes reset obs
            # Terminal obs is in info["final_observation"] or checked via terminated
            if terminated and not truncated:
                won = True  # terminated=True means goal reached in MountainCar

            # Use the REAL terminal observation for learning, not the auto-reset
            if done and "final_observation" in info:
                learn_next_state = info["final_observation"]
            else:
                learn_next_state = next_state

            # ── LEARN (Q-update + Flux + Watcher) ──
            p_bonus = 0.0
            if use_niodoo and memory is not None:
                p_bonus = memory.persistence_bonus() * 0.1  # Small additive shaping
            energy = agent.learn(state, action, reward, learn_next_state,
                                 persistence_bonus=p_bonus)

            # Store experience for dream replay
            agent.remember(state, action, reward, learn_next_state, energy)

            # Log to TDA brain (6D: pos, vel, Q, flux, delta, energy)
            s = agent.discretize(state)
            q = agent.q_table[s, action]
            flux = agent.flux[s, action]
            ns = agent.discretize(learn_next_state)
            delta = abs(reward + 0.999 * np.max(agent.q_table[ns])
                        - agent.q_table[s, action])
            brain.add_log([state[0], state[1], q, flux, delta, energy])

            # ── NIODOO: Flinch-tag states into persistent graph ──
            if use_niodoo and memory is not None and steps % NIODOO_TAG_INTERVAL == 0:
                content = f"pos:{state[0]:.2f},vel:{state[1]:.3f},a:{action},e:{energy:.3f}"
                node_id = memory.flinch_tag(content, state[1], state)
                if prev_node_id:
                    memory.connect_nodes(prev_node_id, node_id,
                                         weight=abs(state[1]))
                prev_node_id = node_id

            state = next_state
            steps += 1
            # Track max position using learn_next_state (real terminal obs)
            max_pos = max(max_pos, learn_next_state[0])

        # ── Episode Done ──
        max_positions.append(max_pos)
        splat_counts.append(len(agent.splat_memory.splats))

        if won:
            success_count += 1
            step_counts.append(steps)
            if first_success_ep is None:
                first_success_ep = episode
                print(f"\n  🎯 FIRST SUCCESS at episode {episode}! "
                      f"(Steps: {steps})")

            # Strong pleasure splat at goal
            final_obs = info.get("final_observation", state)
            agent.splat_memory.store_experience(
                final_obs, 1, 1.0, 100.0, success=True
            )
            agent.commit_episode(True)

            # Niodoo: tag success
            if use_niodoo and memory is not None:
                memory.flinch_tag(
                    f"SUCCESS ep:{episode} steps:{steps}",
                    1.0, np.array([final_obs[0], final_obs[1]])
                )

            if success_count <= 10 or success_count % 100 == 0:
                print(f"  Ep {episode}: 🚩 WIN #{success_count} "
                      f"in {steps} steps")
        else:
            agent.commit_episode(False)

        # Splat decay + consolidation
        agent.splat_memory.decay_and_consolidate()

        # ── Progress Report ──
        if (episode + 1) % 200 == 0:
            rate = success_count / (episode + 1) * 100
            s_stats = agent.splat_memory.get_stats()
            w_stats = agent.watcher.get_stats()
            niodoo_info = ""
            if use_niodoo and memory is not None:
                m_stats = memory.get_stats()
                niodoo_info = (f"\n     Niodoo: {m_stats['nodes']} nodes, "
                               f"{m_stats['flinches']} flinches, "
                               f"chain={m_stats['chain_length']}")

            print(f"\n  ── Episode {episode+1}/{total_episodes} ──")
            print(f"     Wins: {success_count} ({rate:.1f}%)")
            print(f"     Splats: {s_stats['count']} "
                  f"(pain: {s_stats.get('alive_pain', 0)}, "
                  f"pleasure: {s_stats.get('alive_pleasure', 0)})")
            print(f"     Watcher: groove={w_stats['groove_deepenings']}, "
                  f"debris={w_stats['debris_clearings']}, "
                  f"garden={w_stats['garden_reinforcements']}")
            if niodoo_info:
                print(f"     {niodoo_info.strip()}")

        # Telemetry per-episode
        ep_data = {
            "episode": episode,
            "max_pos": float(max_pos),
            "steps": steps,
            "success": won,
            "total_wins": success_count,
            "beta": float(beta),
            "splat_count": len(agent.splat_memory.splats),
        }
        if use_niodoo and memory is not None:
            ep_data["niodoo_nodes"] = len(memory.nodes)
            ep_data["niodoo_chain"] = memory.chain_length
        telemetry.log_episode(ep_data)

        # ── TDA Metacognition ──
        if use_tda and (episode + 1) % TDA_INTERVAL == 0 \
                and len(brain.buffer) >= 100:
            brain.analyze()
            ctrl.normalize()
            tda_events.append(episode)

        # ── Dream Cycle ──
        if (episode + 1) % DREAM_INTERVAL == 0:
            agent.dream_cycle()

        # ── Niodoo Memory Maintenance ──
        if use_niodoo and memory is not None \
                and (episode + 1) % NIODOO_PRUNE_INTERVAL == 0:
            memory.curate_prune()

    env.close()

    # ── RESULTS ──────────────────────────────────────────────────────────
    s_stats = agent.splat_memory.get_stats()
    w_stats = agent.watcher.get_stats()
    avg_steps = float(np.mean(step_counts)) if step_counts else 0

    print("\n" + "=" * 70)
    print("  RESULTS: UNIFIED TDA-NIODOO ALGORITHM")
    print("=" * 70)
    print(f"  Subsystems:    {flag_str}")
    print(f"  Total Wins:    {success_count}/{total_episodes} "
          f"({success_count/total_episodes*100:.1f}%)")
    print(f"  First Success: Episode {first_success_ep}")
    print(f"  Avg Steps:     {avg_steps:.0f}")
    print(f"  Splats Alive:  {s_stats['count']} "
          f"(pain: {s_stats.get('alive_pain', 0)}, "
          f"pleasure: {s_stats.get('alive_pleasure', 0)})")
    print(f"  Watcher:       groove={w_stats['groove_deepenings']}, "
          f"debris={w_stats['debris_clearings']}")

    if use_niodoo and memory is not None:
        m_stats = memory.get_stats()
        print(f"  Niodoo:        {m_stats['nodes']} nodes, "
              f"{m_stats['edges']} edges, "
              f"{m_stats['flinches']} flinches")
        print(f"  Persistence:   bonus={m_stats['persistence_bonus']:.2f}, "
              f"chain={m_stats['chain_length']}")

    print(f"\n  ── COMPARISON (Gymnasium 1.1 auto-reset fixed) ──")
    print(f"  Raw Q-SMA+TDA baseline: 0/500 (0.0%)")
    print(f"  Physics Engine:         2000/2000 (100% — no learning)")
    print(f"  Unified:                {success_count}/{total_episodes} "
          f"({success_count/total_episodes*100:.1f}%)")

    if success_count > 0:
        print(f"  ✅ Beating true Q-SMA baseline ({success_count} > 0)")
    print("=" * 70)

    # Finalize telemetry
    telemetry.finalize({
        "total_wins": success_count,
        "total_episodes": total_episodes,
        "win_rate": success_count / total_episodes,
        "avg_steps": avg_steps,
        "first_success": first_success_ep,
        "tda_events": len(tda_events),
    })
    print(f"  📝 Telemetry saved to {telemetry.path}")

    # ── PLOTS ────────────────────────────────────────────────────────────
    if SAVE_PLOTS:
        _plot_unified_results(max_positions, splat_counts, tda_events,
                              success_count, first_success_ep, flag_str,
                              total_episodes)

    return success_count


def _plot_unified_results(max_positions, splat_counts, tda_events,
                          success_count, first_success_ep, flag_str,
                          total_episodes):
    """Generate 4-panel diagnostic plot."""
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle(
        f'Unified TDA-Niodoo — {success_count}/{total_episodes} Wins '
        f'(First: ep {first_success_ep}) [{RUN_TIMESTAMP}]\n'
        f'Subsystems: {flag_str}',
        fontsize=13, fontweight='bold'
    )
    window = 50

    # 1. Learning Curve
    ax1 = axes[0, 0]
    ax1.plot(max_positions, alpha=0.15, linewidth=0.5, color='steelblue')
    if len(max_positions) >= window:
        rolling = np.convolve(max_positions, np.ones(window)/window,
                              mode='valid')
        ax1.plot(range(window-1, len(max_positions)), rolling,
                 color='navy', linewidth=2)
    ax1.axhline(y=0.5, color='green', linestyle='--', alpha=0.7, label='Goal')
    for ev in tda_events:
        ax1.axvline(x=ev, color='orange', alpha=0.05, linewidth=1)
    ax1.set_xlabel('Episode')
    ax1.set_ylabel('Max Position')
    ax1.set_title('Learning Curve (Max Position)')
    ax1.legend(fontsize=8)

    # 2. Rolling Win Rate
    ax2 = axes[0, 1]
    wins_binary = [1 if p >= 0.5 else 0 for p in max_positions]
    if len(wins_binary) >= window:
        rolling_rate = np.convolve(wins_binary, np.ones(window)/window,
                                   mode='valid') * 100
        ax2.plot(range(window-1, len(wins_binary)), rolling_rate,
                 color='darkgreen', linewidth=2)
    ax2.axhline(y=681/2000*100, color='blue', linestyle='--', alpha=0.5,
                label=f'Q-SMA baseline ({681/2000*100:.1f}%)')
    ax2.set_xlabel('Episode')
    ax2.set_ylabel('Win Rate (%)')
    ax2.set_title(f'Rolling {window}-Episode Win Rate')
    ax2.set_ylim(0, 105)
    ax2.legend(fontsize=8)

    # 3. Splat Memory Growth
    ax3 = axes[1, 0]
    ax3.plot(splat_counts, color='purple', linewidth=1.5)
    ax3.set_xlabel('Episode')
    ax3.set_ylabel('Active Splats')
    ax3.set_title('Memory Growth\n(splats alive after decay/consolidation)')

    # 4. Cumulative Wins
    ax4 = axes[1, 1]
    cum_wins = np.cumsum([1 if p >= 0.5 else 0 for p in max_positions])
    ax4.plot(cum_wins, color='darkred', linewidth=2)
    ax4.set_xlabel('Episode')
    ax4.set_ylabel('Cumulative Wins')
    ax4.set_title('Cumulative Win Count')
    ax4.axhline(y=681, color='blue', linestyle='--', alpha=0.5,
                label='Q-SMA baseline (681)')
    ax4.legend(fontsize=8)

    plt.tight_layout()
    fname = f'unified_results_{RUN_TIMESTAMP}.png'
    plt.savefig(fname, dpi=150)
    plt.savefig('unified_results.png', dpi=150)
    print(f"  📊 Results saved to {fname}")
    plt.close()


# ── ENTRY POINT ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Unified TDA-Niodoo Mountain Car Algorithm"
    )
    parser.add_argument('--no-seed', action='store_true',
                        help='Disable physics instinct seeding')
    parser.add_argument('--no-tda', action='store_true',
                        help='Disable TDA metacognition')
    parser.add_argument('--no-niodoo', action='store_true',
                        help='Disable Niodoo graph memory')
    parser.add_argument('--no-splat', action='store_true',
                        help='Disable splat reflex in act()')
    parser.add_argument('--episodes', type=int, default=TOTAL_EPISODES,
                        help=f'Number of episodes (default: {TOTAL_EPISODES})')
    parser.add_argument('--render', action='store_true',
                        help='Show Gymnasium visual')

    args = parser.parse_args()
    run_unified(args)
