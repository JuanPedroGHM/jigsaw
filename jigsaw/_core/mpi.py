"""MPI transports of the neighbor exchanges.

mpi4py, mpi4dl and CuPy are optional, so they are imported on first use.

MPI accesses CUDA memory outside any stream. Work queued on the current stream has to
finish before a buffer is handed over, receive buffers included: zeroing them is queued
too.
"""

import importlib
from functools import cache
from typing import Any, Protocol

import torch
import torch.distributed as dist


def require(module: str) -> Any:
    """Import an optional module.

    Parameters
    ----------
    module : str
        Dotted name of the module.

    Returns
    -------
    Any
        The module.

    Raises
    ------
    ImportError
        If the module cannot be imported.
    """
    try:
        return importlib.import_module(module)
    except ImportError as error:
        package = module.partition(".")[0]
        raise ImportError(
            f"the MPI transports need the optional package {package!r}: {error}"
        ) from error


# --- Communicators ----------------------------------------------------------------


def get_mpi_comm(group: dist.ProcessGroup) -> Any:
    """Return the MPI communicator over the ranks of ``group``, in the same order.

    Cached per list of ranks. The first call is collective over ``group``.

    Parameters
    ----------
    group : dist.ProcessGroup
        Process group to mirror.

    Returns
    -------
    mpi4py.MPI.Intracomm
        Communicator in which each process has its rank within ``group``.

    Raises
    ------
    ImportError
        If mpi4py is missing.
    RuntimeError
        If the ranks of ``MPI.COMM_WORLD`` differ from the global ranks of
        ``torch.distributed``, or MPI does not support calls from several threads.
    """
    return _create_mpi_comm(tuple(dist.get_process_group_ranks(group)))


@cache
def _create_mpi_comm(ranks: tuple[int, ...]) -> Any:
    """Create the communicator over the global ``ranks``."""
    MPI = require("mpi4py.MPI")  # noqa: N806
    world = MPI.COMM_WORLD
    if (world.rank, world.size) != (dist.get_rank(), dist.get_world_size()):
        raise RuntimeError(
            f"MPI rank {world.rank} of {world.size} does not match torch.distributed "
            f"rank {dist.get_rank()} of {dist.get_world_size()}; start every process "
            "with the MPI launcher and take the torch.distributed ranks from it"
        )
    # The backward pass communicates from the threads of autograd.
    if MPI.Query_thread() < MPI.THREAD_SERIALIZED:
        raise RuntimeError("the MPI transports need at least MPI_THREAD_SERIALIZED")
    return world.Create_group(world.group.Incl(ranks))


@cache
def _create_mpi4dl_comm(ranks: tuple[int, ...]) -> Any:
    """Wrap the communicator over the global ``ranks`` for mpi4dl."""
    return require("mpi4dl").Communicator(_create_mpi_comm(ranks))


# --- Transports -------------------------------------------------------------------


class MPIWork:
    """Wait handle of an MPI request, usable like a ``dist.Work``.

    Parameters
    ----------
    request : Any
        Request of mpi4py or mpi4dl.
    tensor : torch.Tensor
        Tensor MPI reads or writes, kept alive with the handle.
    """

    def __init__(self, request: Any, tensor: torch.Tensor) -> None:
        self._request = request
        self._tensor = tensor

    def wait(self) -> bool:
        """Block until the data has been sent, or has arrived in the tensor.

        Returns
        -------
        bool
            ``True``.
        """
        self._request.Wait()
        return True

    def is_completed(self) -> bool:
        """Return whether the MPI request has completed.

        Returns
        -------
        bool
            Whether :meth:`wait` returns without waiting for a peer.
        """
        return bool(self._request.Test())


class Transport(Protocol):
    """Point-to-point operations of a transport, as in ``torch.distributed``."""

    def isend(  # numpydoc ignore=PR01
        self, tensor: torch.Tensor, *, group_dst: int, group: dist.ProcessGroup
    ) -> dist.Work | MPIWork | None:
        """Start sending ``tensor`` to rank ``group_dst`` of ``group``."""

    def irecv(  # numpydoc ignore=PR01
        self, tensor: torch.Tensor, *, group_src: int, group: dist.ProcessGroup
    ) -> dist.Work | MPIWork | None:
        """Start receiving into ``tensor`` from rank ``group_src`` of ``group``."""


class _MPITransport:
    """Plain ``Isend`` and ``Irecv`` of contiguous buffers.

    CUDA tensors need a CUDA-aware MPI. Messages are limited to 2 GiB.
    """

    def isend(
        self, tensor: torch.Tensor, *, group_dst: int, group: dist.ProcessGroup
    ) -> MPIWork:
        tensor = tensor.contiguous()
        request = get_mpi_comm(group).Isend(self._buffer(tensor), dest=group_dst)
        return MPIWork(request, tensor)

    def irecv(
        self, tensor: torch.Tensor, *, group_src: int, group: dist.ProcessGroup
    ) -> MPIWork:
        if not tensor.is_contiguous():
            raise ValueError("comm='mpi' needs a contiguous receive buffer")
        request = get_mpi_comm(group).Irecv(self._buffer(tensor), source=group_src)
        return MPIWork(request, tensor)

    @staticmethod
    def _buffer(tensor: torch.Tensor) -> list[Any]:
        """Describe ``tensor`` as bytes, since MPI has no bf16."""
        if tensor.is_cuda:
            torch.cuda.current_stream(tensor.device).synchronize()
        MPI = require("mpi4py.MPI")  # noqa: N806
        return [MPI.buffer.fromaddress(tensor.data_ptr(), tensor.nbytes), MPI.BYTE]


class _MPI4DLTransport:
    """``isend`` and ``irecv`` of mpi4dl, which packs strided tensors itself.

    Messages are limited to 2 GiB.
    """

    def isend(
        self, tensor: torch.Tensor, *, group_dst: int, group: dist.ProcessGroup
    ) -> MPIWork:
        if _is_column_major(tensor):
            tensor = tensor.contiguous()
        request = self._comm(group).isend(
            self._array(tensor), dest=group_dst, send_metadata=False
        )
        return MPIWork(request, tensor)

    def irecv(
        self, tensor: torch.Tensor, *, group_src: int, group: dist.ProcessGroup
    ) -> MPIWork:
        if _is_column_major(tensor):
            raise ValueError("comm='mpi4dl' cannot receive into a column-major tensor")
        request = self._comm(group).irecv(
            source=group_src, out=self._array(tensor), send_metadata=False
        )
        return MPIWork(request, tensor)

    @staticmethod
    def _comm(group: dist.ProcessGroup) -> Any:
        return _create_mpi4dl_comm(tuple(dist.get_process_group_ranks(group)))

    @staticmethod
    def _array(tensor: torch.Tensor) -> Any:
        """Return ``tensor`` in a form mpi4dl reads and writes in place."""
        # DLPack does not export tensors that require a gradient.
        tensor = tensor.detach()
        if tensor.is_contiguous():
            # The strides DLPack reports for axes of size 1 can hide this from mpi4dl.
            tensor = tensor.view(-1)
        if tensor.is_cuda:
            # mpi4dl packs on, and waits for, the current stream of CuPy only.
            stream = torch.cuda.current_stream(tensor.device)
            cupy_stream = require("cupy").cuda.get_current_stream(tensor.get_device())
            if stream.cuda_stream != cupy_stream.ptr:
                stream.synchronize()
            return tensor
        # On the CPU, mpi4dl unpacks into NumPy arrays only, and NumPy has no bf16.
        if tensor.dtype is torch.bfloat16:
            tensor = tensor.view(torch.int16)
        return tensor.numpy()


def _is_column_major(tensor: torch.Tensor) -> bool:
    """Return whether ``tensor`` is contiguous in column-major order only.

    mpi4dl sends such a tensor in its memory order, which a receiver with another
    layout reads as a transposed tensor.
    """
    return (
        not tensor.is_contiguous()
        and tensor.permute(*reversed(range(tensor.ndim))).is_contiguous()
    )


MPI_TRANSPORT: Transport = _MPITransport()
MPI4DL_TRANSPORT: Transport = _MPI4DLTransport()
