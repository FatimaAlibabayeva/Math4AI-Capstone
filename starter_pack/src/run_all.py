"""Master script: run all experiments in sequence.

Usage:  python starter_pack/src/run_all.py
"""
import sys, os, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def section(title):
    print("\n" + "=" * 60)
    print(f" {title}")
    print("=" * 60)


def main():
    t0 = time.time()

    section("1/5  SANITY CHECKS")
    from run_sanity_checks import main as run_sanity_checks
    run_sanity_checks()

    section("2/5  SYNTHETIC EXPERIMENTS")
    from run_synthetic import main as run_synthetic
    run_synthetic()

    section("3/5  DIGITS BENCHMARK")
    from run_digits import main as run_digits
    run_digits()

    section("4/5  ABLATION STUDIES")
    from run_ablations import main as run_ablations
    run_ablations()

    section("5/5  TRACK A: PCA / SVD ANALYSIS")
    from run_track_a import main as run_track_a
    run_track_a()

    elapsed = time.time() - t0
    print("\n" + "=" * 60)
    print(f"ALL EXPERIMENTS COMPLETED in {elapsed:.1f}s")
    print("=" * 60)
    print("Figures  -> starter_pack/figures/")
    print("Results  -> starter_pack/results/")


if __name__ == "__main__":
    main()
