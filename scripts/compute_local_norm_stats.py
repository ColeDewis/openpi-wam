"""
compute norm stats from everything in dataset folder

state is follower jp and action is leader jp. dont really care just want a way to normalize wam actions
"""
from pathlib import Path

import h5py
import numpy as np
import tyro

from openpi.shared import normalize


def compute_stats(data):
    data = np.concatenate(data, axis=0)
    return normalize.NormStats(
        mean=data.mean(axis=0),
        std=data.std(axis=0),
        q01=np.quantile(data, 0.01, axis=0),
        q99=np.quantile(data, 0.99, axis=0),
    )


def main(
    dataset_dir: str = "dataset",
    output_dir: str = "wam/config/hil",
):
    states, actions = [], []

    for path in sorted(Path(dataset_dir).glob("*.hdf5")):
        with h5py.File(path, "r") as f:
            states.append(f["low_dim/follower_jp"][:-1])
            actions.append(f["low_dim/leader_jp"][1:])

    if not actions:
        raise ValueError(f"No HDF5 demonstrations in {dataset_dir}")

    normalize.save(output_dir, {
        "state": compute_stats(states),
        "actions": compute_stats(actions),
    })

    print(f"Saved {output_dir}/norm_stats.json")


if __name__ == "__main__":
    tyro.cli(main)
