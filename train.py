"""Train all models and write the files the app, API and CLI use.

    python train.py                 # real California Housing data (needs internet once)
    python train.py --out model     # same, explicit output folder

`--standin` trains on synthetic data for offline testing only. The result is flagged as
stand-in in every model's metadata and the app shows a warning banner for it.
"""
import argparse

from hpp import pipeline


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="model", help="output folder (default: model)")
    ap.add_argument("--standin", action="store_true", help="use synthetic stand-in data (testing only)")
    args = ap.parse_args()

    summary = pipeline.run(args.out, standin=args.standin)
    print(f"Data source: {summary['data_source']}  rows: {summary['n_rows']}")
    print(f"{'model':<44}{'MAE':>7}{'RMSE':>8}{'R2':>7}{'CV R2':>9}{'80% cov':>9}")
    for m in summary["models"].values():
        t = m["test"]
        print(f"{m['label']:<44}{t['MAE']:>7.3f}{t['RMSE']:>8.3f}{t['R2']:>7.3f}"
              f"{m['cv_r2_mean']:>9.3f}{m['interval']['test_coverage']:>9.1%}")
    print(f"Saved to {args.out}/")


if __name__ == "__main__":
    main()
