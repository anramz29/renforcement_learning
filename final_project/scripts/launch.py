"""Generic parallel launcher: runs (config, seed) pairs as subprocesses, capped at
--max-workers concurrent jobs. Each run is single-threaded (config.torch_threads=1),
so this is the thing that actually uses all CPU cores.
"""
import argparse
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor


def run_one(job):
    cfg, seed = job
    cmd = [sys.executable, "-m", "sac_her.train", "--config", cfg, "--seed", str(seed)]
    print("RUN", " ".join(cmd), flush=True)
    r = subprocess.run(cmd)
    return cfg, seed, r.returncode


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--configs", nargs="+", required=True)
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--max-workers", type=int, default=8)
    args = p.parse_args()

    jobs = [(c, s) for c in args.configs for s in args.seeds]
    print(f"Launching {len(jobs)} jobs ({len(args.configs)} configs x {len(args.seeds)} seeds), "
          f"max_workers={args.max_workers}", flush=True)

    failed = []
    with ThreadPoolExecutor(max_workers=args.max_workers) as ex:
        for cfg, seed, rc in ex.map(run_one, jobs):
            status = "OK" if rc == 0 else "FAILED"
            print(f"[{status}] {cfg} seed={seed}", flush=True)
            if rc != 0:
                failed.append((cfg, seed))

    if failed:
        print(f"\n{len(failed)} job(s) failed: {failed}", file=sys.stderr)
        sys.exit(1)
    print("\nAll jobs completed successfully.")


if __name__ == "__main__":
    main()
