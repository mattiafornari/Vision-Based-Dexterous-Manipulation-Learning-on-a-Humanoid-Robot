#!/usr/bin/env python3
"""Trim the last N seconds from RSI HDF5 demo files.

Usage:
    python trim_rsi_hdf5.py --dir /path/to/dataset_rsi/ --trim_seconds 2.0 --dt 0.02
    python trim_rsi_hdf5.py --dir /path/to/dataset_rsi/ --trim_frames 100

Inspects first, then trims in-place (with backup).
"""
import argparse
import glob
import os
import shutil

import h5py
import numpy as np


def inspect_hdf5(path: str, depth: int = 0):
    """Print HDF5 structure."""
    with h5py.File(path, "r") as f:
        def _visit(name, obj):
            prefix = "  " * (name.count("/") + 1)
            if isinstance(obj, h5py.Dataset):
                print(f"{prefix}{name}: shape={obj.shape} dtype={obj.dtype}")
            else:
                print(f"{prefix}{name}/")
        print(f"\n{'='*60}")
        print(f"File: {os.path.basename(path)}")
        print(f"{'='*60}")
        # Top-level attrs
        for k, v in f.attrs.items():
            print(f"  [attr] {k} = {v}")
        f.visititems(_visit)


def trim_hdf5(path: str, n_trim: int, backup: bool = True):
    """Trim last n_trim timesteps from all time-indexed datasets.

    Heuristic: any dataset whose first axis matches the longest
    first-axis length is considered time-indexed and gets trimmed.
    """
    if backup:
        bak = path + ".bak"
        if not os.path.exists(bak):
            shutil.copy2(path, bak)
            print(f"  Backup → {bak}")

    with h5py.File(path, "a") as f:
        # Find the max time length across all datasets
        max_len = 0
        all_datasets = []
        def _collect(name, obj):
            nonlocal max_len
            if isinstance(obj, h5py.Dataset):
                all_datasets.append((name, obj.shape))
                if len(obj.shape) > 0 and obj.shape[0] > max_len:
                    max_len = obj.shape[0]
        f.visititems(_collect)

        if max_len == 0:
            print("  No datasets found, skipping.")
            return

        new_len = max_len - n_trim
        if new_len <= 0:
            print(f"  ERROR: n_trim={n_trim} >= max_len={max_len}, skipping.")
            return

        print(f"  Max time axis: {max_len} → trimming to {new_len} (cutting {n_trim} frames)")

        trimmed = []
        for name, shape in all_datasets:
            if len(shape) > 0 and shape[0] == max_len:
                ds = f[name]
                data = ds[:][:new_len]
                del f[name]
                f.create_dataset(name, data=data)
                trimmed.append(name)

        # Update any attrs that store episode length
        for attr in ["num_steps", "num_frames", "episode_length", "length", "T"]:
            if attr in f.attrs:
                old = int(f.attrs[attr])
                if old == max_len:
                    f.attrs[attr] = new_len
                    print(f"  [attr] {attr}: {old} → {new_len}")

        # Also check inside groups (e.g. demo_0/attrs)
        def _fix_attrs(name, obj):
            if isinstance(obj, h5py.Group):
                for attr in ["num_steps", "num_frames", "episode_length", "length", "T"]:
                    if attr in obj.attrs and int(obj.attrs[attr]) == max_len:
                        obj.attrs[attr] = new_len
                        print(f"  [attr] {name}/{attr}: {max_len} → {new_len}")
        f.visititems(_fix_attrs)

        print(f"  Trimmed {len(trimmed)} datasets: {trimmed[:5]}{'...' if len(trimmed) > 5 else ''}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", required=True, help="Directory with HDF5 files")
    parser.add_argument("--trim_seconds", type=float, default=None,
                        help="Seconds to trim from end")
    parser.add_argument("--trim_frames", type=int, default=None,
                        help="Frames to trim from end (overrides --trim_seconds)")
    parser.add_argument("--dt", type=float, default=0.02,
                        help="Sim dt per frame (default: 0.02 = 50Hz)")
    parser.add_argument("--inspect_only", action="store_true",
                        help="Just print structure, don't trim")
    parser.add_argument("--no_backup", action="store_true")
    args = parser.parse_args()

    files = sorted(glob.glob(os.path.join(args.dir, "*.hdf5"))) + \
            sorted(glob.glob(os.path.join(args.dir, "*.h5")))

    if not files:
        print(f"No HDF5 files in {args.dir}")
        return

    print(f"Found {len(files)} file(s)")

    if args.inspect_only:
        for f in files:
            inspect_hdf5(f)
        return

    if args.trim_frames is not None:
        n_trim = args.trim_frames
    elif args.trim_seconds is not None:
        n_trim = int(args.trim_seconds / args.dt)
    else:
        # Default: inspect only
        for f in files:
            inspect_hdf5(f)
        print("\nSpecify --trim_seconds or --trim_frames to trim.")
        return

    print(f"\nTrimming {n_trim} frames ({n_trim * args.dt:.2f}s at dt={args.dt})")
    for f in files:
        print(f"\nProcessing: {os.path.basename(f)}")
        trim_hdf5(f, n_trim, backup=not args.no_backup)

    print("\nDone. Verify with --inspect_only")


if __name__ == "__main__":
    main()