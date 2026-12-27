"""Event readers, fixed-grid encoders and splits. Builds the benchmark data from the official raw files:

    python3 src/data.py {nmnist,shd,dvs128} --raw FOLDER --output data/processed
"""

from __future__ import annotations

import argparse
import io
import json
import struct
import tarfile
import zipfile
from functools import partial
from pathlib import Path

import numpy as np

NMNIST_BIN_US = 30_000
NMNIST_BINS = 10
NMNIST_POOL = 2
NMNIST_SIZE = 34

DVS_BIN_US = 100_000  # tonic stores milliseconds; this value is overridden if timestamps are in ms
DVS_BINS = 10
# Same factor of two used for N-MNIST. A factor of eight fills the 16 by 16
# frame (most pixels on in every bin), and the eleven gesture classes then
# sit near chance for a nearest-centroid readout.
DVS_POOL = 2
DVS_SIZE = 128
SHD_BINS = 16
SHD_CHANNELS = 140
SHD_VAL_SPEAKERS = (6, 7, 8)
SHD_TEST_SPEAKERS = (4, 5)
DVS_VAL_PEOPLE = (1, 4, 15, 18)
SPLIT_SEED = 2026
VAL_FRACTION = 0.10


def read_nmnist_bin(content: bytes):
    raw = np.frombuffer(content, dtype=np.uint8)
    usable = raw.size - (raw.size % 5)
    raw = raw[:usable].reshape(-1, 5)
    x = raw[:, 0].astype(np.int16)
    y = raw[:, 1].astype(np.int16)
    p = (raw[:, 2] >> 7).astype(np.int16)
    t = (
        (raw[:, 2].astype(np.uint32) & np.uint32(127)) << np.uint32(16)
        | (raw[:, 3].astype(np.uint32) << np.uint32(8))
        | raw[:, 4].astype(np.uint32)
    )
    return x, y, p, t.astype(np.int64)


def encode_events(x, y, p, t, height, width, pool, n_bins, bin_us):
    """Binary occupancy on a pooled grid. Time is measured from the first event.

    Returns the flat frame (n_bins, height/pool * width/pool * 2) and a pair
    (events_in_window, events_with_valid_coordinates).
    """
    out_h = height // pool
    out_w = width // pool
    din = out_h * out_w * 2
    frame = np.zeros((n_bins, din), dtype=np.uint8)
    n = len(t)
    if n == 0:
        return frame, 0, 0
    valid = (x >= 0) & (x < width) & (y >= 0) & (y < height) & (p >= 0) & (p <= 1)
    n_valid = int(valid.sum())
    if n_valid == 0:
        return frame, 0, 0
    t0 = int(t[valid].min())
    bin_id = (t.astype(np.int64) - t0) // int(bin_us)
    keep = valid & (bin_id >= 0) & (bin_id < n_bins)
    xs = (x[keep] // pool).astype(np.int64)
    ys = (y[keep] // pool).astype(np.int64)
    ps = p[keep].astype(np.int64)
    bs = bin_id[keep].astype(np.int64)
    flat = bs * din + (ys * out_w + xs) * 2 + ps
    frame.reshape(-1)[flat] = 1
    return frame, int(keep.sum()), n_valid


def stratified_split(labels, fraction, seed):
    rng = np.random.default_rng(seed)
    train_parts = []
    val_parts = []
    for label in np.unique(labels):
        idx = np.flatnonzero(labels == label)
        rng.shuffle(idx)
        n_val = int(round(len(idx) * fraction))
        n_val = min(max(n_val, 1), len(idx) - 1)
        val_parts.append(idx[:n_val])
        train_parts.append(idx[n_val:])
    train_idx = np.sort(np.concatenate(train_parts))
    val_idx = np.sort(np.concatenate(val_parts))
    return train_idx, val_idx


def bin_occupancy(path: Path):
    """Mean fraction of on pixels in each time bin. Reads a uint8 frame memmap."""
    frames = np.load(path, mmap_mode="r")
    # Average over samples and pixels, one number per time bin.
    return [float(frames[:, t].mean()) for t in range(frames.shape[1])]


def _write_memmap(path, frames_iter, n, n_bins, din):
    mmap = np.lib.format.open_memmap(path, mode="w+", dtype=np.uint8, shape=(n, n_bins, din))
    kept = 0
    valid = 0
    for i, (frame, n_kept, n_valid) in enumerate(frames_iter):
        mmap[i] = frame
        kept += n_kept
        valid += n_valid
    mmap.flush()
    return int(kept), int(valid)


def _nmnist_files(root: Path, split: str):
    """(label, reader) of every recording in path order, from Train.zip / Test.zip or their unpacked folders."""
    archive = next(root.rglob(f"{split}.zip"), None)
    if archive:
        bundle = zipfile.ZipFile(archive)
        names = sorted(name for name in bundle.namelist() if name.endswith(".bin"))
        return [(int(Path(name).parent.name), partial(bundle.read, name)) for name in names]
    files = sorted((p.parent.name, p.name, p) for p in root.rglob("*.bin") if split in p.parts)
    return [(int(label), path.read_bytes) for label, _, path in files]


def prepare_nmnist(root: Path, processed: Path):
    train_files, test_files = _nmnist_files(root, "Train"), _nmnist_files(root, "Test")
    if len(train_files) != 60000 or len(test_files) != 10000:
        raise RuntimeError(f"Unexpected N-MNIST counts: {len(train_files)} train, {len(test_files)} test")
    din = (NMNIST_SIZE // NMNIST_POOL) ** 2 * 2

    def frames(files):
        for _, read in files:
            x, y, p, t = read_nmnist_bin(read())
            yield encode_events(x, y, p, t, NMNIST_SIZE, NMNIST_SIZE, NMNIST_POOL, NMNIST_BINS, NMNIST_BIN_US)

    processed.mkdir(parents=True, exist_ok=True)
    train_kept, train_valid = _write_memmap(processed / "nmnist_train_frames.npy", frames(train_files), 60000, NMNIST_BINS, din)
    test_kept, test_valid = _write_memmap(processed / "nmnist_test_frames.npy", frames(test_files), 10000, NMNIST_BINS, din)
    train_labels = np.array([label for label, _ in train_files], dtype=np.int64)
    test_labels = np.array([label for label, _ in test_files], dtype=np.int64)
    np.save(processed / "nmnist_train_labels.npy", train_labels)
    np.save(processed / "nmnist_test_labels.npy", test_labels)
    train_idx, val_idx = stratified_split(train_labels, VAL_FRACTION, SPLIT_SEED)
    np.save(processed / "nmnist_train_idx.npy", train_idx)
    np.save(processed / "nmnist_val_idx.npy", val_idx)
    meta = {
        "dataset": "N-MNIST",
        "sensor": [NMNIST_SIZE, NMNIST_SIZE, 2],
        "pool": NMNIST_POOL,
        "grid": [NMNIST_SIZE // NMNIST_POOL, NMNIST_SIZE // NMNIST_POOL],
        "n_bins": NMNIST_BINS,
        "bin_us": NMNIST_BIN_US,
        "window_us": NMNIST_BINS * NMNIST_BIN_US,
        "din": din,
        "n_train_files": 60000,
        "n_test_files": 10000,
        "n_fit": int(len(train_idx)),
        "n_val": int(len(val_idx)),
        "events_in_window_train": train_kept,
        "events_valid_xy_train": train_valid,
        "events_in_window_test": test_kept,
        "events_valid_xy_test": test_valid,
        "window_fraction_train": train_kept / train_valid if train_valid else None,
        "window_fraction_test": test_kept / test_valid if test_valid else None,
        "split_seed": SPLIT_SEED,
        "val_fraction": VAL_FRACTION,
        "classes": 10,
        "bin_occupancy_train": bin_occupancy(processed / "nmnist_train_frames.npy"),
        "bin_occupancy_test": bin_occupancy(processed / "nmnist_test_frames.npy"),
    }
    if meta["window_fraction_train"] is None or meta["window_fraction_train"] < 0.95:
        raise RuntimeError(
            "N-MNIST training events are not covered by the 300 ms window. "
            f"Fraction in window: {meta['window_fraction_train']}"
        )
    (processed / "nmnist_meta.json").write_text(json.dumps(meta, indent=2))
    return meta


def _save_counts(path: Path, counts, labels, parts):
    """Event counts per clip, time bin and input channel. Counts above 255 are cut to fit one byte."""
    path.parent.mkdir(parents=True, exist_ok=True)
    partial_file = path.with_name("partial.npz")  # an interrupted build never looks finished
    np.savez_compressed(partial_file, counts=np.minimum(np.array(counts), 255).astype(np.uint8),
                        y=np.array(labels, dtype=np.int64), part=np.array(parts))
    partial_file.replace(path)


def prepare_shd(root: Path, processed: Path):
    """Spiking Heidelberg Digits (needs h5py): 16 equal time bins per clip, 700 / 5 = 140 channels.

    Splits never share a speaker: 6, 7 and 8 are held out of the official
    training file for validation; the test split is speakers 4 and 5, who
    appear only in the official test file.
    """
    import h5py

    counts, labels, parts = [], [], []
    for split in ("train", "test"):
        with h5py.File(next(root.rglob(f"shd_{split}.h5"))) as data:
            speakers = data["extra/speaker"][:]
            times, units = data["spikes/times"][:], data["spikes/units"][:]
            for i, (speaker, label) in enumerate(zip(speakers, data["labels"][:])):
                if split == "test" and speaker not in SHD_TEST_SPEAKERS:
                    continue
                t = times[i]
                bins = np.minimum((t * SHD_BINS / t.max()).astype(int), SHD_BINS - 1)
                cells = np.bincount(bins * SHD_CHANNELS + units[i] // 5, minlength=SHD_BINS * SHD_CHANNELS)
                counts.append(cells.reshape(SHD_BINS, SHD_CHANNELS))
                labels.append(label)
                parts.append("test" if split == "test" else "val" if speaker in SHD_VAL_SPEAKERS else "fit")
    _save_counts(processed / "shd.npz", counts, labels, parts)


def read_aedat(content: bytes):
    """Polarity events of an AEDAT 3.1 recording as (x, y, polarity, time in microseconds), in time order."""
    end = b"#!END-HEADER\r\n"
    offset, packets = content.index(end) + len(end), []
    while offset < len(content):
        kind, _, size, _, overflow, _, number, valid = struct.unpack_from("<HH6I", content, offset)
        offset += 28
        if kind == 1:
            if size != 8 or overflow:
                raise RuntimeError("Unexpected AEDAT event layout")
            packet = np.frombuffer(content, "<u4", 2 * number, offset).reshape(-1, 2)
            packets.append(packet if valid == number else packet[packet[:, 0] & 1 == 1])
        offset += size * number
    data, time = np.concatenate(packets).T
    if np.any(time[1:] < time[:-1]):
        order = np.argsort(time, kind="stable")
        data, time = data[order], time[order]
    return (data >> 17) & 0x1FFF, (data >> 2) & 0x1FFF, (data >> 1) & 1, time


def prepare_dvs128(root: Path, processed: Path, n_bins: int = DVS_BINS):
    """DVS128 Gesture from IBM's original recordings: equal time bins per gesture on a 64 x 64 x 2 grid.

    Every labelled gesture is used from start to end. Splits never share a
    person: 1, 4, 15 and 18 are held out of IBM's training list for
    validation; the test split is IBM's own, people 24 to 29.
    """
    folder = next(root.rglob("trials_to_train.txt")).parent
    size = DVS_SIZE // DVS_POOL
    counts, labels, parts = [], [], []
    for split in ("train", "test"):
        for name in sorted(filter(None, (folder / f"trials_to_{split}.txt").read_text().split())):
            stem = Path(name).stem
            person = int(stem[4:6])
            x, y, polarity, time = read_aedat((folder / f"{stem}.aedat").read_bytes())
            pixel = ((y // DVS_POOL) * size + x // DVS_POOL) * 2 + polarity
            gestures = np.loadtxt(folder / f"{stem}_labels.csv", delimiter=",", skiprows=1, dtype=np.int64, ndmin=2)
            for label, start, stop in gestures:
                first, last = np.searchsorted(time, (start, stop))
                bins = (time[first:last].astype(np.int64) - start) * n_bins // (stop - start)
                cells = np.bincount(bins * size * size * 2 + pixel[first:last], minlength=n_bins * size * size * 2)
                counts.append(np.minimum(cells, 255).astype(np.uint8).reshape(n_bins, -1))
                labels.append(label - 1)
                parts.append("test" if split == "test" else "val" if person in DVS_VAL_PEOPLE else "fit")
    file = "dvs128.npz" if n_bins == DVS_BINS else f"dvs128_{n_bins}.npz"
    _save_counts(processed / file, counts, labels, parts)


def parse_dvs_array(obj):
    if isinstance(obj, np.ndarray) and obj.dtype.names:
        x = np.asarray(obj["x"], dtype=np.int16)
        y = np.asarray(obj["y"], dtype=np.int16)
        p = np.asarray(obj["p"])
        p = (p > 0).astype(np.int16) if np.any(p < 0) else p.astype(np.int16)
        t = np.asarray(obj["t"]).astype(np.int64)
        return x, y, p, t
    arr = np.asarray(obj)
    if arr.ndim == 2 and arr.shape[1] >= 4:
        return arr[:, 0].astype(np.int16), arr[:, 1].astype(np.int16), arr[:, 2].astype(np.int16), arr[:, 3].astype(np.int64)
    raise RuntimeError(f"Unrecognized DVS event array shape={getattr(arr, 'shape', None)} dtype={getattr(arr, 'dtype', None)}")


def load_dvs_events(path: Path):
    return parse_dvs_array(np.load(path, allow_pickle=True))


def iter_dvs_tar(tar_path: Path):
    """Yield (name, label, events) for each recording without unpacking the archive."""
    with tarfile.open(tar_path, "r:gz") as archive:
        for member in archive:
            if not member.isfile() or not member.name.endswith(".npy"):
                continue
            extracted = archive.extractfile(member)
            if extracted is None:
                continue
            events = parse_dvs_array(np.load(io.BytesIO(extracted.read()), allow_pickle=True))
            yield member.name, int(Path(member.name).stem), events


def prepare_dvs(root: Path, processed: Path):
    """root contains ibmGestureTrain and ibmGestureTest."""
    splits = {"train": root / "ibmGestureTrain", "test": root / "ibmGestureTest"}
    files = {}
    for name, folder in splits.items():
        found = sorted(folder.glob("*/*.npy"))
        if not found:
            found = sorted(folder.glob("**/*.npy"))
        files[name] = found
    n_train, n_test = len(files["train"]), len(files["test"])
    if (n_train, n_test) not in {(1077, 264), (1176, 288)}:
        raise RuntimeError(f"Unexpected DVS128 counts: {n_train} train, {n_test} test")
    din = (DVS_SIZE // DVS_POOL) ** 2 * 2

    def labels_of(paths):
        out = []
        for path in paths:
            out.append(int(path.stem))
        return np.array(out, dtype=np.int64)

    sample_t = load_dvs_events(files["train"][0])[3]
    # Values above one million are microseconds. The tonic release uses milliseconds.
    time_unit = "us" if int(sample_t.max()) > 1_000_000 else "ms"
    # Ten bins. The width is chosen from the training files only, starting at
    # one second and widening while the training window keeps less than 70%.
    unit_per_second = 1_000_000 if time_unit == "us" else 1_000
    chosen_seconds = None
    for seconds in (1, 2, 3, 6):
        bin_width = seconds * unit_per_second // DVS_BINS
        kept = 0
        valid = 0
        for path in files["train"]:
            x, y, p, t = load_dvs_events(path)
            _, n_kept, n_valid = encode_events(x, y, p, t, DVS_SIZE, DVS_SIZE, DVS_POOL, DVS_BINS, bin_width)
            kept += n_kept
            valid += n_valid
        fraction = kept / valid if valid else 0.0
        chosen_seconds = seconds
        if fraction >= 0.70:
            break

    def frames(paths):
        for path in paths:
            x, y, p, t = load_dvs_events(path)
            yield encode_events(x, y, p, t, DVS_SIZE, DVS_SIZE, DVS_POOL, DVS_BINS, bin_width)

    processed.mkdir(parents=True, exist_ok=True)
    train_kept, train_valid = _write_memmap(
        processed / "dvs_train_frames.npy", frames(files["train"]), n_train, DVS_BINS, din
    )
    test_kept, test_valid = _write_memmap(
        processed / "dvs_test_frames.npy", frames(files["test"]), n_test, DVS_BINS, din
    )
    train_labels = labels_of(files["train"])
    test_labels = labels_of(files["test"])
    if train_labels.min() < 0 or train_labels.max() > 10:
        raise RuntimeError(f"DVS labels outside 0..10: {train_labels.min()}..{train_labels.max()}")
    np.save(processed / "dvs_train_labels.npy", train_labels)
    np.save(processed / "dvs_test_labels.npy", test_labels)
    train_idx, val_idx = stratified_split(train_labels, VAL_FRACTION, SPLIT_SEED)
    np.save(processed / "dvs_train_idx.npy", train_idx)
    np.save(processed / "dvs_val_idx.npy", val_idx)
    meta = {
        "dataset": "DVS128 Gesture",
        "sensor": [DVS_SIZE, DVS_SIZE, 2],
        "pool": DVS_POOL,
        "grid": [DVS_SIZE // DVS_POOL, DVS_SIZE // DVS_POOL],
        "n_bins": DVS_BINS,
        "time_unit_detected": time_unit,
        "window_seconds": chosen_seconds,
        "bin_width_in_file_units": bin_width,
        "bin_us": bin_width if time_unit == "us" else bin_width * 1000,
        "window_us": DVS_BINS * (bin_width if time_unit == "us" else bin_width * 1000),
        "din": din,
        "n_train_files": n_train,
        "n_test_files": n_test,
        "n_fit": int(len(train_idx)),
        "n_val": int(len(val_idx)),
        "events_in_window_train": train_kept,
        "events_valid_xy_train": train_valid,
        "events_in_window_test": test_kept,
        "events_valid_xy_test": test_valid,
        "window_fraction_train": train_kept / train_valid if train_valid else None,
        "window_fraction_test": test_kept / test_valid if test_valid else None,
        "split_seed": SPLIT_SEED,
        "val_fraction": VAL_FRACTION,
        "classes": int(max(train_labels.max(), test_labels.max()) + 1),
        "source": "tonic preprocessed IBM DVS Gesture, recordings already cut into one gesture each",
        "bin_occupancy_train": bin_occupancy(processed / "dvs_train_frames.npy"),
        "bin_occupancy_test": bin_occupancy(processed / "dvs_test_frames.npy"),
    }
    if meta["window_fraction_train"] is None or meta["window_fraction_train"] < 0.70:
        raise RuntimeError(
            "DVS128 training events are still outside the widest six-second window. "
            f"Fraction in window: {meta['window_fraction_train']}"
        )
    (processed / "dvs_meta.json").write_text(json.dumps(meta, indent=2))
    return meta


def _scan_dvs_tar(tar_path: Path):
    """One pass: count recordings and coverage at each candidate window."""
    stats = {seconds: [0, 0] for seconds in (1, 2, 3, 6)}
    n_files = 0
    time_unit = None
    unit = None
    for _, _, (x, y, p, t) in iter_dvs_tar(tar_path):
        if time_unit is None:
            time_unit = "us" if int(t.max()) > 1_000_000 else "ms"
            unit = 1_000_000 if time_unit == "us" else 1_000
        n_files += 1
        for seconds in stats:
            width = seconds * unit // DVS_BINS
            _, n_kept, n_valid = encode_events(x, y, p, t, DVS_SIZE, DVS_SIZE, DVS_POOL, DVS_BINS, width)
            stats[seconds][0] += n_kept
            stats[seconds][1] += n_valid
    if time_unit is None:
        raise RuntimeError(f"No recordings in {tar_path}")
    return n_files, time_unit, unit, stats


def prepare_dvs_archives(train_tar: Path, test_tar: Path, processed: Path):
    """Encode DVS128 from the compressed archives. The unpacked recordings do not fit on disk."""
    din = (DVS_SIZE // DVS_POOL) ** 2 * 2
    n_train, time_unit, unit, stats = _scan_dvs_tar(train_tar)
    n_test, _, _, _ = _scan_dvs_tar(test_tar)
    if (n_train, n_test) not in {(1077, 264), (1176, 288)}:
        raise RuntimeError(f"Unexpected DVS128 counts: {n_train} train, {n_test} test")
    chosen_seconds = 6
    bin_width = 6 * unit // DVS_BINS
    for seconds in (1, 2, 3, 6):
        kept, valid = stats[seconds]
        fraction = kept / valid if valid else 0.0
        chosen_seconds = seconds
        bin_width = seconds * unit // DVS_BINS
        if fraction >= 0.70:
            break

    def frames(tar_path: Path):
        labels = []
        for _, label, (x, y, p, t) in iter_dvs_tar(tar_path):
            labels.append(label)
            yield encode_events(x, y, p, t, DVS_SIZE, DVS_SIZE, DVS_POOL, DVS_BINS, bin_width)
        frames.labels = labels

    processed.mkdir(parents=True, exist_ok=True)
    train_kept, train_valid = _write_memmap(
        processed / "dvs_train_frames.npy", frames(train_tar), n_train, DVS_BINS, din
    )
    train_labels = np.array(frames.labels, dtype=np.int64)
    test_kept, test_valid = _write_memmap(
        processed / "dvs_test_frames.npy", frames(test_tar), n_test, DVS_BINS, din
    )
    test_labels = np.array(frames.labels, dtype=np.int64)
    if train_labels.min() < 0 or train_labels.max() > 10:
        raise RuntimeError(f"DVS labels outside 0..10: {train_labels.min()}..{train_labels.max()}")
    np.save(processed / "dvs_train_labels.npy", train_labels)
    np.save(processed / "dvs_test_labels.npy", test_labels)
    train_idx, val_idx = stratified_split(train_labels, VAL_FRACTION, SPLIT_SEED)
    np.save(processed / "dvs_train_idx.npy", train_idx)
    np.save(processed / "dvs_val_idx.npy", val_idx)
    meta = {
        "dataset": "DVS128 Gesture",
        "sensor": [DVS_SIZE, DVS_SIZE, 2],
        "pool": DVS_POOL,
        "grid": [DVS_SIZE // DVS_POOL, DVS_SIZE // DVS_POOL],
        "n_bins": DVS_BINS,
        "time_unit_detected": time_unit,
        "window_seconds": chosen_seconds,
        "bin_width_in_file_units": bin_width,
        "bin_us": bin_width if time_unit == "us" else bin_width * 1000,
        "window_us": DVS_BINS * (bin_width if time_unit == "us" else bin_width * 1000),
        "din": din,
        "n_train_files": n_train,
        "n_test_files": n_test,
        "n_fit": int(len(train_idx)),
        "n_val": int(len(val_idx)),
        "events_in_window_train": train_kept,
        "events_valid_xy_train": train_valid,
        "events_in_window_test": test_kept,
        "events_valid_xy_test": test_valid,
        "window_fraction_train": train_kept / train_valid if train_valid else None,
        "window_fraction_test": test_kept / test_valid if test_valid else None,
        "split_seed": SPLIT_SEED,
        "val_fraction": VAL_FRACTION,
        "classes": int(max(train_labels.max(), test_labels.max()) + 1),
        "source": "tonic preprocessed IBM DVS Gesture, read from the compressed archives",
        "bin_occupancy_train": bin_occupancy(processed / "dvs_train_frames.npy"),
        "bin_occupancy_test": bin_occupancy(processed / "dvs_test_frames.npy"),
    }
    if meta["window_fraction_train"] is None or meta["window_fraction_train"] < 0.70:
        raise RuntimeError(
            "DVS128 training events are still outside the widest six-second window. "
            f"Fraction in window: {meta['window_fraction_train']}"
        )
    (processed / "dvs_meta.json").write_text(json.dumps(meta, indent=2))
    return meta


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dataset", choices=("nmnist", "shd", "dvs128"))
    parser.add_argument("--raw", type=Path, default=Path("data"), help="Folder that holds the official files, at any depth")
    parser.add_argument("--output", type=Path, default=Path("data/processed"))
    parser.add_argument("--bins", type=int, default=DVS_BINS, help="Time bins per gesture, DVS128 only")
    args = parser.parse_args()
    if args.dataset == "dvs128":
        prepare_dvs128(args.raw, args.output, args.bins)
    else:
        {"nmnist": prepare_nmnist, "shd": prepare_shd}[args.dataset](args.raw, args.output)
    print(f"{args.dataset}: built from the official files in {args.output}")


if __name__ == "__main__":
    main()
