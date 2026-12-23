"""Helpers for the tests of the optional MPI transports."""

import ctypes

import pytest
import torch
from mpi4py import MPI

MPI_COMMS = ["mpi", "mpi4dl"]


def column_major(x: torch.Tensor) -> torch.Tensor:
    """Return ``x`` laid out contiguously in column-major order."""
    order = tuple(reversed(range(x.ndim)))
    return x.permute(order).contiguous().permute(order)


def require_transport(comm: str, device: torch.device) -> None:
    """Skip the test if this environment cannot run ``comm`` on ``device``."""
    if comm == "all_to_all" and device.type != "cuda":
        pytest.skip("all_to_all needs CUDA")
    if comm == "mpi4dl":
        pytest.importorskip("mpi4dl")
    if comm in MPI_COMMS and device.type == "cuda":
        # An MPI that cannot read device pointers crashes instead of raising.
        query = getattr(ctypes.CDLL(MPI.__file__), "MPIX_Query_cuda_support", None)
        if query is None or not query():
            pytest.skip("MPI is not CUDA-aware")
