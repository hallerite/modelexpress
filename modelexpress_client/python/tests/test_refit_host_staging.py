# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Host staging: the whole version is read into pinned host memory while the
engine serves, and installation only copies it to the device."""

import pytest
import torch

import modelexpress_rl.inference.host_arena as host_arena_module
import modelexpress_rl.inference.nixl_staged_transfer as module
from modelexpress_rl import ModelExpressGeneratorConfig, VllmGeneratorContext
from modelexpress_rl.inference.plan import StreamingSettings
from modelexpress_rl.refit.reshard.types import IncompleteRefit
from tests.test_refit_bounded_descriptors import _check_values, harness  # noqa: F401

_SYNCHRONIZE = torch.cuda.synchronize
_IS_AVAILABLE = torch.cuda.is_available


class _FakeHostArena:
    """Host memory without CUDA; starts dirty so unwritten bytes show."""

    released = []
    pin_error = None

    def __init__(self, nbytes, device_id):
        self.tensor = torch.full((nbytes,), 255, dtype=torch.uint8)

    @property
    def nbytes(self):
        return self.tensor.numel()

    def pin(self):
        if _FakeHostArena.pin_error is not None:
            raise _FakeHostArena.pin_error

    def pieces(self, offset, nbytes):
        yield offset, offset + nbytes

    def release(self):
        _FakeHostArena.released.append(self.tensor)
        self.tensor = None


@pytest.fixture
def fake_host_arena(monkeypatch):
    """Requested before ``harness``, which pins the arena when it builds the transfer."""
    _FakeHostArena.released = []
    _FakeHostArena.pin_error = None
    monkeypatch.setattr(module, "HostArena", _FakeHostArena)


def _host(count: int = 1, host_bytes: int = 1 << 16) -> StreamingSettings:
    return StreamingSettings(1024, "cuda", count, staging_host_bytes=host_bytes)


def _registered_hosts(harness):
    return [
        tensor for tensor in harness.transfer._manager.registered.values()
        if harness.transfer._host_arena is not None
        and tensor is harness.transfer._host_arena.tensor
    ]


@pytest.mark.parametrize("harness", [_host(1), _host(2)], indirect=True)
def test_reads_finish_in_prepare_and_install_from_host_memory(fake_host_arena, harness) -> None:
    # Pinned and registered from startup on, before any version exists.
    harness.transfer._await_host_arena()
    assert len(_registered_hosts(harness)) == 1
    prepared = harness.prepare()
    posts = harness.events.count("post")
    assert posts == 1 and harness.events[-1] == "await"
    assert prepared.metrics["host_stage_bytes"] > 0
    # Bytes the trainer changes after staging do not reach this install.
    for values in harness.sources.values():
        values.add_(100)
    metrics, installed = harness.collect(prepared)
    assert harness.events.count("post") == posts
    for values in harness.sources.values():
        values.sub_(100)
    _check_values(harness, installed)
    assert metrics["batches"] == len(prepared.batches)
    assert metrics["h2d_bytes"] == sum(batch.nbytes for batch in prepared.batches)
    # The CUDA arenas only receive copies; the NIC writes the host arena alone.
    assert len(harness.transfer._manager.registered) == 1
    assert len(harness.transfer._staging_arenas) == harness.streaming.staging_buffers
    assert prepared.transport.mem_type == "DRAM"


@pytest.mark.parametrize("harness", [_host(2)], indirect=True)
def test_unwritten_host_bytes_are_zero_for_every_version(fake_host_arena, harness) -> None:
    first = harness.prepare()
    _, installed = harness.collect(first)
    _check_values(harness, installed)
    for values in harness.sources.values():
        values.add_(3)
    harness.transfer._host_arena.tensor.fill_(255)
    for arena in harness.transfer._staging_arenas:
        arena.fill_(255)
    second = harness.prepare()
    assert second.metrics["host_zero_bytes"] > 0
    host = harness.transfer._host_arena.tensor
    gaps = harness.transfer._host_gaps(second)
    assert gaps and all(not host[first:last].any() for first, last in gaps)
    warm, installed = harness.collect(second)
    _check_values(harness, installed)
    assert warm["descriptor_cache_hits"] == len(second.batches)


@pytest.mark.parametrize("harness", [_host(2)], indirect=True)
def test_reset_keeps_the_pinned_arena_and_registers_it_again(fake_host_arena, harness) -> None:
    harness.collect(harness.prepare())
    arena = harness.transfer._host_arena
    harness.transfer.reset_workspace()
    assert harness.transfer._host_arena is arena and arena.tensor is not None
    assert harness.transfer._host_registration is None
    assert not harness.transfer._manager.registered
    _, installed = harness.collect(harness.prepare())
    _check_values(harness, installed)
    assert len(_registered_hosts(harness)) == 1
    harness.transfer.close()
    assert harness.transfer._host_arena is None
    assert len(_FakeHostArena.released) == 1
    assert not harness.transfer._manager.registered


@pytest.mark.parametrize("harness", [_host(1, host_bytes=256)], indirect=True)
def test_a_version_larger_than_the_host_arena_fails_before_any_read(fake_host_arena, harness) -> None:
    with pytest.raises(IncompleteRefit, match="raise staging_host_bytes"):
        harness.prepare()
    assert "post" not in harness.events


@pytest.mark.parametrize("harness", [_host(2)], indirect=True)
def test_failed_host_read_resets_the_workspace_and_installs_nothing(
    fake_host_arena, harness, monkeypatch
) -> None:
    original = module.NixlReshardTransport.await_reads

    def fail(self, posted, **_kwargs):
        raise RuntimeError("wire failed")

    monkeypatch.setattr(module.NixlReshardTransport, "await_reads", fail)
    with pytest.raises(RuntimeError, match="wire failed"):
        harness.prepare()
    assert "shutdown" in harness.events
    assert harness.transfer._host_arena is not None
    assert harness.transfer._host_registration is None
    monkeypatch.setattr(module.NixlReshardTransport, "await_reads", original)
    _, installed = harness.collect(harness.prepare())
    _check_values(harness, installed)


@pytest.mark.parametrize("harness", [_host(2)], indirect=True)
def test_a_failed_pin_fails_every_update_loudly(fake_host_arena, harness) -> None:
    harness.transfer._host_pinning.join()
    _FakeHostArena.pin_error = OSError("no memory")
    harness.transfer._host_registration = None
    harness.transfer._host_pinning = module.threading.Thread(target=harness.transfer._pin_host_arena)
    harness.transfer._host_pinning.start()
    for _ in range(2):
        with pytest.raises(RuntimeError, match="could not be pinned"):
            harness.prepare()
    assert "post" not in harness.events


@pytest.mark.parametrize("harness", [_host(2)], indirect=True)
def test_an_unread_transfer_is_not_installed(fake_host_arena, harness) -> None:
    prepared = harness.prepare()
    harness.transfer._host_prefetched = None
    with pytest.raises(RuntimeError, match="not read into host memory"):
        harness.collect(prepared)


def test_host_staging_requires_cuda_arenas_and_bounded_staging():
    context = VllmGeneratorContext(model=object(), vllm_config=object())
    with pytest.raises(ValueError, match="requires staging_buffer_bytes"):
        ModelExpressGeneratorConfig(engine_context=context, staging_host_bytes=1 << 20)
    with pytest.raises(ValueError, match="requires CUDA staging arenas"):
        ModelExpressGeneratorConfig(
            engine_context=context, staging_host_bytes=1 << 20,
            staging_buffer_bytes=1 << 20, staging_device="cpu",
        )
    with pytest.raises(ValueError, match="staging_host_bytes must be positive"):
        ModelExpressGeneratorConfig(
            engine_context=context, staging_host_bytes=0, staging_buffer_bytes=1 << 20,
        )


def test_host_arena_refuses_to_cross_the_available_memory_floor(monkeypatch):
    sizes = {"MemAvailable": 10 << 30, "MemTotal": 40 << 30}
    monkeypatch.setattr(host_arena_module, "_meminfo_bytes", sizes.__getitem__)
    monkeypatch.delenv("MX_HOST_STAGING_MIN_AVAILABLE_BYTES", raising=False)
    monkeypatch.setattr(torch, "empty", pytest.fail)
    with pytest.raises(RuntimeError, match="below the"):
        host_arena_module.HostArena(7 << 30, 0)
    monkeypatch.setenv("MX_HOST_STAGING_MIN_AVAILABLE_BYTES", str(9 << 30))
    with pytest.raises(RuntimeError, match="below the"):
        host_arena_module.HostArena(2 << 30, 0)


_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def test_pieces_split_where_registrations_meet(monkeypatch):
    monkeypatch.setattr(host_arena_module, "_REGISTRATION_BYTES", 8)
    arena = object.__new__(host_arena_module.HostArena)
    assert list(arena.pieces(3, 14)) == [(3, 8), (8, 16), (16, 17)]
    assert list(arena.pieces(8, 8)) == [(8, 16)]


@_cuda
def test_host_arena_is_pinned_near_its_gpu(monkeypatch):
    monkeypatch.setattr(host_arena_module, "_REGISTRATION_BYTES", 2 << 20)
    arena = host_arena_module.HostArena(8 << 20, 0)
    try:
        arena.pin()
        assert arena.nbytes == 8 << 20 and len(arena._registered) == 4
        assert arena.tensor.data_ptr() % (2 << 20) == 0
        arena.tensor.copy_(torch.arange(8 << 20, dtype=torch.int64).to(torch.uint8))
        device = torch.zeros(5 << 20, dtype=torch.uint8, device="cuda:0")
        offset = 1 << 20
        for first, last in arena.pieces(offset, 5 << 20):
            device[first - offset : last - offset].copy_(arena.tensor[first:last], non_blocking=True)
        torch.cuda.synchronize()
        assert torch.equal(device.cpu(), arena.tensor[offset : offset + (5 << 20)])
    finally:
        arena.release()
    assert arena.tensor is None and not arena._registered


@_cuda
@pytest.mark.parametrize("harness", [_host(2, host_bytes=8 << 20)], indirect=True)
def test_batches_copy_to_cuda_arenas_on_their_own_stream(harness, monkeypatch) -> None:
    monkeypatch.setattr(torch.cuda, "synchronize", _SYNCHRONIZE)
    monkeypatch.setattr(torch.cuda, "is_available", _IS_AVAILABLE)
    monkeypatch.setattr(
        module._NixlStagedTransfer,
        "_allocate_arena",
        lambda self, size: torch.empty(size, dtype=torch.uint8, device="cuda:0"),
    )
    first = harness.prepare()
    _, installed = harness.collect(first)
    _check_values(harness, {name: value.cpu() for name, value in installed.items()})
    for values in harness.sources.values():
        values.add_(3)
    second = harness.prepare()
    metrics, installed = harness.collect(second)
    _check_values(harness, {name: value.cpu() for name, value in installed.items()})
    assert harness.transfer._copy_stream is not None
    assert metrics["h2d_s"] > 0
