"""Reproduce the figures and tables of the report.

python main.py              figures and tables, from the saved results
python main.py --quick      200 training steps per condition, to check the code
python main.py --full       train the runs missing from results/, then the figures
python main.py --only ex1   some exercises only
"""
import argparse
import importlib

import run

EXERCISES = ["ex1", "ex2", "ex3_zipf", "ex3_hard", "ex3_channel",
             "ex4_lewis", "ex4_ref", "ex5", "exC_noise", "exC_population"]


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--only", nargs="+", choices=EXERCISES, default=EXERCISES)
    args = parser.parse_args()
    run.RESULTS.mkdir(exist_ok=True)
    run.FIGURES.mkdir(exist_ok=True)

    for name in args.only:
        print("==", name)
        exercise = importlib.import_module(f"exercises.{name}")
        if args.quick:
            for condition in exercise.RUNS:
                scores = run.train_and_score(condition, seed=0, steps=200)["scores"]
                print(f"  {condition}: accuracy {scores['acc_seen']:.2f}")
            continue
        if args.full:
            run.run_many(exercise.RUNS)
        if hasattr(exercise, "main"):
            exercise.main()
        else:
            print("  analysis not written yet")


if __name__ == "__main__":
    main()
