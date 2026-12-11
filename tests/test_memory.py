"""Memory manager, pools, tiled tensors, device cache, streamer, out-of-core."""
from __future__ import annotations

import os
import threading

import numpy as np
import pytest

import hyperqc
from hyperqc.errors import HyperQCMemoryError
from hyperqc.memory import (BlockStreamer, DeviceCache, DiskArray, HostBufferPool, MemoryManager,
                            PinnedPool, TiledTensor, create_array, get_memory_manager,
                            should_store)

MIB = 2**20


def test_reservations_respect_budget():
    hyperqc.configure(ram_limit_gb=0.25)
    mgr = MemoryManager()
    assert mgr.budget("ram") == int(0.25 * 2**30)
    with mgr.reserving("ram", 100 * MIB, "a") as r:
        assert mgr.reserved("ram") == 100 * MIB
        with pytest.raises(HyperQCMemoryError):
            mgr.reserve("ram", 200 * MIB, "too big")
        assert mgr.try_reserve("ram", 200 * MIB) is None
        assert r.nbytes == 100 * MIB
    assert mgr.reserved("ram") == 0
    assert mgr.stats()["ram"]["denied_requests"] == 2
    assert mgr.stats()["ram"]["peak_reserved"] == 100 * MIB


def test_choose_tier_falls_through_to_disk_only_when_allowed():
    hyperqc.configure(ram_limit_gb=0.1, device="cpu", out_of_core=True, disk_limit_gb=1.0)
    mgr = MemoryManager()
    assert mgr.choose_tier(10 * MIB, prefer=("ram", "disk")) == "ram"
    assert mgr.choose_tier(300 * MIB, prefer=("ram", "disk")) == "disk"
    hyperqc.configure(out_of_core=False)
    with pytest.raises(HyperQCMemoryError):
        MemoryManager().choose_tier(300 * MIB, prefer=("ram", "disk"))


def test_host_pool_reuses_and_evicts():
    pool = HostBufferPool(capacity_bytes=8 * MIB)
    a = pool.acquire((1000, 100))
    assert a.shape == (1000, 100) and a.dtype == np.float64
    a[:] = 1.0
    pool.release(a)
    b = pool.acquire((999, 100))            # same size class -> reused
    assert pool.stats()["hits"] == 1
    pool.release(b)
    big = [pool.acquire((MIB,), np.uint8) for _ in range(12)]
    for x in big:
        pool.release(x)
    st = pool.stats()
    assert st["cached_bytes"] <= st["capacity_bytes"]
    assert st["evictions"] > 0
    pool.release(np.zeros(10))              # foreign array: ignored, no crash


def test_disk_array_roundtrip_and_cleanup(rng):
    hyperqc.configure(disk_limit_gb=0.5)
    data = rng.standard_normal((64, 128))
    disk = DiskArray(data.shape, name="t")
    path = disk.path
    disk.array[:] = data
    disk.flush()
    assert os.path.exists(path)
    np.testing.assert_array_equal(np.array(disk.array), data)
    reserved = get_memory_manager().reserved("disk")
    assert reserved >= data.nbytes
    disk.close()
    assert not os.path.exists(path)
    assert get_memory_manager().reserved("disk") == reserved - data.nbytes


def test_create_array_spills_to_disk(rng):
    hyperqc.configure(ram_limit_gb=0.05, disk_limit_gb=0.5, device="cpu")
    arr, tier, handle = create_array((200, 1000), name="small")       # 1.6 MB
    assert tier == "ram"
    handle.release()
    arr, tier, handle = create_array((20000, 1000), name="big")       # 160 MB > 50 MB budget
    assert tier == "disk"
    arr[:10] = 3.0
    assert float(arr[5, 5]) == 3.0
    handle.close()


def test_tiled_tensor_host_home(rng):
    hyperqc.configure(device="cpu")
    data = rng.standard_normal((37, 8, 9))
    before = get_memory_manager().reserved("ram")
    with TiledTensor(data.shape, tile_rows=10, home="ram", name="x") as t:
        assert t.n_tiles == 4
        assert get_memory_manager().reserved("ram") == before + data.nbytes
        for i, lo, hi in t.tiles():
            t.write(lo, hi, data[lo:hi])
        np.testing.assert_array_equal(t.to_numpy(), data)
        np.testing.assert_array_equal(t.host(10, 20), data[10:20])
        assert t.residency(0) == {"ram"}
    assert get_memory_manager().reserved("ram") == before


def test_tiled_tensor_disk_home(rng):
    hyperqc.configure(device="cpu", disk_limit_gb=0.5)
    data = rng.standard_normal((50, 300))
    with TiledTensor(data.shape, tile_rows=16, home="disk", name="d") as t:
        for i, lo, hi in t.tiles():
            t.write(lo, hi, data[lo:hi])
        np.testing.assert_array_equal(t.to_numpy(), data)
        path = t._disk.path
        assert os.path.exists(path)
    assert not os.path.exists(path)


def test_should_store():
    assert should_store(recompute_s=1.0, expected_reuses=3, nbytes=10, tier_available_bytes=100)
    assert not should_store(1.0, 3, nbytes=1000, tier_available_bytes=100)     # does not fit
    assert not should_store(1.0, 0, nbytes=10, tier_available_bytes=100)       # never reused
    assert not should_store(0.01, 5, 10, 100, move_s=0.5)                      # cheaper to redo


# ------------------------------------------------------------------ GPU
@pytest.mark.gpu
def test_pinned_pool_is_bounded(cp):
    pool = PinnedPool(capacity_bytes=8 * MIB)
    a = pool.acquire(4 * MIB)
    b = pool.acquire(4 * MIB)
    assert a is not None and b is not None
    assert pool.acquire(MIB) is None                 # over capacity -> refused, not raised
    assert pool.stats()["refused"] == 1
    view = a.array((1024, 512), np.float64)
    view[:] = 2.0
    a.release()
    c = pool.acquire(4 * MIB)                        # reused
    assert c is not None and pool.stats()["reused"] == 1
    b.release()
    c.release()
    assert pool.stats()["pinned_bytes"] <= pool.capacity_bytes


@pytest.mark.gpu
def test_tiled_tensor_device_cache_consistency(rng, cp):
    data = rng.standard_normal((40, 500))
    cache = DeviceCache(capacity_bytes=2 * 10 * 500 * 8, name="test")   # room for 2 tiles
    with TiledTensor(data.shape, tile_rows=10, home="ram", name="c", device_cache=cache) as t:
        for i, lo, hi in t.tiles():
            t.write(lo, hi, data[lo:hi])
        d0 = t.device(0, 10)
        np.testing.assert_array_equal(cp.asnumpy(d0), data[0:10])
        assert t.residency(0) == {"ram", "vram"}
        t.device(0, 10)
        assert cache.stats()["hits"] == 1
        t.device(10, 20)
        t.device(20, 30)                                 # evicts tile 0 (LRU)
        assert cache.stats()["evictions"] >= 1
        assert "vram" not in t.residency(0)
        # read/write consistency: a host write invalidates the device copy
        t.device(20, 30)
        new = rng.standard_normal((10, 500))
        t.write(20, 30, new)
        assert "vram" not in t.residency(2)
        np.testing.assert_array_equal(cp.asnumpy(t.device(20, 30)), new)
    assert cache.stats()["entries"] == 0


@pytest.mark.gpu
def test_tiled_tensor_vram_home(rng, cp):
    data = rng.standard_normal((12, 64))
    with TiledTensor(data.shape, tile_rows=5, home="vram", name="v") as t:
        t.write(0, 5, data[0:5])
        t.write(5, 12, cp.asarray(data[5:12]))
        np.testing.assert_array_equal(t.to_numpy(), data)
        assert isinstance(t.device(0, 5), cp.ndarray)
    assert get_memory_manager().reserved("vram") == 0


@pytest.mark.gpu
@pytest.mark.parametrize("use_pinned", [True, False])
def test_block_streamer_delivers_all_blocks_in_order(rng, cp, use_pinned):
    blocks = [rng.standard_normal((50 + 7 * k, 300)) for k in range(9)]
    produced = []

    def fill(k, buf):
        produced.append(threading.get_ident())
        buf[...] = blocks[k]

    st = BlockStreamer(len(blocks), lambda k: blocks[k].shape, fill, use_pinned=use_pinned,
                       name="test")
    sums = []
    seen = []
    for k, dev in st:
        seen.append(k)
        # queue work on the block and move on immediately: the streamer must
        # not let the next upload overwrite data a queued kernel still reads
        sums.append((dev * dev).sum())
    assert seen == list(range(len(blocks)))
    for k, s in enumerate(sums):
        np.testing.assert_allclose(float(s), float((blocks[k] ** 2).sum()), rtol=1e-12)
    assert st.stats.blocks == len(blocks)
    assert st.stats.nbytes == sum(b.nbytes for b in blocks)
    assert st.stats.pinned == use_pinned
    assert set(produced) != {threading.get_ident()}      # producer ran on its own thread


@pytest.mark.gpu
def test_block_streamer_propagates_producer_error(cp):
    def fill(k, buf):
        if k == 2:
            raise ValueError("boom")
        buf[...] = k

    st = BlockStreamer(5, lambda k: (10, 10), fill, name="err")
    with pytest.raises(ValueError, match="boom"):
        for _k, _dev in st:
            pass


@pytest.mark.gpu
def test_vram_reservation_denied_beyond_budget(cp):
    hyperqc.configure(vram_limit_gb=0.25)
    mgr = MemoryManager()
    assert mgr.budget("vram") <= int(0.25 * 2**30)
    with pytest.raises(HyperQCMemoryError):
        mgr.reserve("vram", 2**30, "too big")
    with pytest.raises(HyperQCMemoryError):
        TiledTensor((2**27,), home="vram", name="huge")    # 1 GiB
