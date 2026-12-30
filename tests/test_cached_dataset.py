import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scenario_factory import write_ids_csv, write_split

from src.data.build_cache import build_split
from src.data.cache_schema import HIVT_LITE_FIELDS, field_specs
from src.data.cached_dataset import (
    CachedSceneDataset,
    ResumableBatchSampler,
    identity_collate,
    read_manifest,
)
from src.predictor.dataset import AV2MotionDataset

IDS = [f"c{i:02d}" for i in range(10)]


@pytest.fixture(scope="module")
def cache(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("cache")
    split_dir = write_split(tmp / "raw", IDS)
    ids_csv = write_ids_csv(tmp / "ids.csv", IDS)
    assert build_split("train_fit", split_dir, ids_csv, tmp / "cache", workers=1, verify=0) == 0
    return tmp / "cache", split_dir


def test_getitems_preserves_requested_order_and_dtypes(cache):
    root, split_dir = cache
    dataset = CachedSceneDataset(root, "train_fit")
    assert len(dataset) == 10
    rows = [7, 2, 9, 2]
    batch = dataset.__getitems__(rows)
    assert batch["index"].tolist() == rows
    assert "scenario_id" not in batch
    expected = {spec.name: spec for spec in field_specs() if spec.name != "scenario_id"}
    assert set(batch) == set(expected) | {"index"}
    for name, spec in expected.items():
        assert batch[name].shape == (4, *spec.shape), name
        assert batch[name].numpy().dtype == spec.dtype, name

    reference = AV2MotionDataset(split_dir, scenario_ids=[IDS[r] for r in rows], max_agents=32)
    for i in range(len(rows)):
        sample = reference[i]
        for name in HIVT_LITE_FIELDS:
            assert torch.equal(batch[name][i], sample[name]), name
    assert dataset.scenario_ids([7, 2]) == ["c07", "c02"]


def test_field_subset_single_item_and_errors(cache):
    root, _ = cache
    dataset = CachedSceneDataset(root, "train_fit", fields=HIVT_LITE_FIELDS)
    item = dataset[3]
    assert set(item) == set(HIVT_LITE_FIELDS) | {"index"}
    assert item["agent_hist"].shape == (32, 50, 6) and item["index"].item() == 3
    with pytest.raises(IndexError):
        dataset.__getitems__([10])
    with pytest.raises(IndexError):
        dataset.__getitems__([])
    with pytest.raises(KeyError, match="unknown"):
        CachedSceneDataset(root, "train_fit", fields=["agent_hist", "nope"])


def test_pickling_drops_memmaps(cache):
    root, _ = cache
    dataset = CachedSceneDataset(root, "train_fit", fields=HIVT_LITE_FIELDS)
    dataset.__getitems__([0])
    assert dataset._arrays is not None
    clone = pickle.loads(pickle.dumps(dataset))
    assert clone._arrays is None
    assert torch.equal(clone[1]["agent_hist"], dataset[1]["agent_hist"])
    assert len(pickle.dumps(dataset)) < 10_000  # paths and manifest only


def test_missing_or_unfinished_or_wrong_schema(cache, tmp_path):
    root, _ = cache
    with pytest.raises(FileNotFoundError, match="no finished cache"):
        read_manifest(tmp_path, "train_fit")
    (tmp_path / "x.partial").mkdir()
    with pytest.raises(FileNotFoundError, match="unfinished"):
        read_manifest(tmp_path, "x")
    bad = tmp_path / "bad"
    bad.mkdir()
    manifest = json.loads((root / "train_fit" / "manifest.json").read_text())
    (bad / "manifest.json").write_text(json.dumps({**manifest, "schema_version": 999}))
    with pytest.raises(ValueError, match="schema"):
        read_manifest(tmp_path, "bad")


def test_sampler_is_deterministic_per_epoch_and_resumable():
    sampler = ResumableBatchSampler(10, batch_size=3, seed=5)
    assert sampler.batches_per_epoch() == 4 and len(sampler) == 4
    sampler.set_epoch(1)
    epoch1 = list(sampler)
    assert sorted(i for b in epoch1 for i in b) == list(range(10))
    assert [len(b) for b in epoch1] == [3, 3, 3, 1]
    assert list(sampler) == epoch1  # iterating again repeats the epoch
    sampler.set_epoch(2)
    assert list(sampler) != epoch1
    sampler.set_epoch(1, start_batch=2)
    assert list(sampler) == epoch1[2:] and len(sampler) == 2
    sampler.set_epoch(1, start_batch=4)
    assert list(sampler) == []
    with pytest.raises(ValueError):
        sampler.set_epoch(1, start_batch=5)
    other = ResumableBatchSampler(10, batch_size=3, seed=5)
    other.set_epoch(1)
    assert list(other) == epoch1


def test_sampler_subset_no_shuffle_and_drop_last():
    subset = ResumableBatchSampler([4, 5, 6, 7, 8], batch_size=2, seed=0)
    subset.set_epoch(0)
    assert sorted(i for b in subset for i in b) == [4, 5, 6, 7, 8]
    ordered = ResumableBatchSampler(5, batch_size=2, shuffle=False)
    assert list(ordered) == [[0, 1], [2, 3], [4]]
    dropped = ResumableBatchSampler(5, batch_size=2, shuffle=False, drop_last=True)
    assert list(dropped) == [[0, 1], [2, 3]]
    with pytest.raises(ValueError):
        ResumableBatchSampler(5, batch_size=0)


@pytest.mark.parametrize("workers", [0, 2])
def test_dataloader_with_persistent_workers_follows_set_epoch(cache, workers):
    root, _ = cache
    dataset = CachedSceneDataset(root, "train_fit", fields=HIVT_LITE_FIELDS)
    sampler = ResumableBatchSampler(len(dataset), batch_size=4, seed=1)
    loader = DataLoader(
        dataset,
        batch_sampler=sampler,
        collate_fn=identity_collate,
        num_workers=workers,
        persistent_workers=workers > 0,
    )
    for epoch, start in ((0, 0), (1, 1), (2, 0)):
        sampler.set_epoch(epoch, start_batch=start)
        seen = [batch["index"].tolist() for batch in loader]
        expected = list(sampler)
        assert seen == expected
        assert all(isinstance(batch, list) for batch in expected)
    np.testing.assert_array_equal(
        next(iter(loader))["agent_hist"].numpy(),
        np.load(root / "train_fit" / "agent_hist.npy")[sampler.epoch_order(2)[:4]],
    )
