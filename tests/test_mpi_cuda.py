"""MPI transports on CUDA tensors, with ranks that may share one GPU.

NCCL refuses two ranks on one GPU, so the process groups here are gloo ones. That needs
a ``--device cpu`` session; the parity tests cover the transports under ``--device cuda``.
"""

import pytest
import torch
import torch.distributed as dist

from jigsaw._core.comm import MPI_TRANSPORTS, CommOp, select_comm_1d
from jigsaw.modules.linear import DistributedLinear, LinearConfig
from jigsaw.modules.roll import DistributedRoll, RollConfig
from jigsaw.modules.roll._distributed_roll import exchange_halo_1d
from tests.mpi_transport import MPI_COMMS, column_major, require_transport
from tests.parity import ShardSpec, all_ranks_ok, assert_close, split_tensor

pytestmark = [pytest.mark.gpu_required, pytest.mark.dist_required]

CPU = torch.device("cpu")
SPEC = ShardSpec(row=1, col=2)
MESHES = [
    pytest.param("process_mesh_dict_1x2", marks=pytest.mark.dist(2), id="1x2"),
    pytest.param("process_mesh_dict_2x2", marks=pytest.mark.dist(4), id="2x2"),
]


@pytest.fixture
def gpu(device) -> torch.device:
    if device.type == "cuda":
        pytest.skip("needs gloo process groups: run with --device cpu")
    gpu = torch.device("cuda", dist.get_rank() % torch.cuda.device_count())
    torch.cuda.set_device(gpu)
    return gpu


@pytest.fixture(params=["default", "side"])
def stream(request, gpu) -> torch.cuda.Stream:
    """Stream the layers run on."""
    if request.param == "default":
        return torch.cuda.default_stream(gpu)
    return torch.cuda.Stream(gpu)


def _check(name, got, expected, tol, mesh) -> None:
    assert_close(name, got.cpu(), expected.cpu(), tol, tol, CPU, mesh["model"])


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("comm", MPI_COMMS)
@pytest.mark.parametrize("mesh_name", MESHES)
def test_linear_matches_torch(gpu, stream, request, mesh_name, comm, dtype):
    require_transport(comm, gpu)
    mesh = request.getfixturevalue(mesh_name)
    tol = 1e-5 if dtype is torch.float32 else 5e-2
    torch.manual_seed(0)
    serial = torch.nn.Linear(16, 8, device=gpu, dtype=dtype)
    x = torch.randn(2, 6, 16, device=gpu, dtype=dtype, requires_grad=True)
    g = torch.randn(2, 6, 8, device=gpu, dtype=dtype)

    layer = DistributedLinear(
        16,
        8,
        local_rank=mesh["model"].rank(),
        device=gpu,
        model_group=mesh["model"],
        row_group=mesh["row"],
        col_group=mesh["col"],
        config=LinearConfig(mesh["model"], device=gpu, comm=comm),
        dtype=dtype,
    )
    weight_spec, bias_spec = ShardSpec(row=0, col=1), ShardSpec(col=0)
    with torch.no_grad():
        layer.weight.copy_(split_tensor(serial.weight, weight_spec, mesh))
        layer.bias.copy_(split_tensor(serial.bias, bias_spec, mesh))
    x_local = split_tensor(x.detach(), SPEC, mesh).requires_grad_()
    g_local = split_tensor(g, SPEC, mesh)

    y = serial(x)
    y.backward(g)
    torch.cuda.synchronize(gpu)
    with torch.cuda.stream(stream):
        y_local = layer(x_local)
        y_local.backward(g_local)
    torch.cuda.synchronize(gpu)

    _check("output", y_local, split_tensor(y, SPEC, mesh), tol, mesh)
    _check("input grad", x_local.grad, split_tensor(x.grad, SPEC, mesh), tol, mesh)
    weight_grad = split_tensor(serial.weight.grad, weight_spec, mesh)
    _check("weight grad", layer.weight.grad, weight_grad, tol, mesh)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("layout", ["contiguous", "strided", "column-major"])
@pytest.mark.parametrize("comm", MPI_COMMS)
@pytest.mark.parametrize("mesh_name", MESHES)
def test_roll_matches_torch(gpu, stream, request, mesh_name, comm, layout, dtype):
    require_transport(comm, gpu)
    mesh = request.getfixturevalue(mesh_name)
    torch.manual_seed(0)
    # A batch of 1 makes the halo along dim 1 contiguous.
    batch = 1 if layout == "contiguous" else 2
    x = torch.randn(batch, 8, 8, 3, device=gpu, dtype=dtype)
    g = torch.randn_like(x)
    layer = DistributedRoll(
        shifts=(2, -3),
        dims=(1, 2),
        distributed_dims=(1, 2),
        spatial_groups=(mesh["row"], mesh["col"]),
        device=gpu,
        dtype=dtype,
        config=RollConfig(gpu, comm=comm),
    )
    x_local, g_local = split_tensor(x, SPEC, mesh), split_tensor(g, SPEC, mesh)
    if layout == "column-major":
        x_local, g_local = column_major(x_local), column_major(g_local)
    x_local.requires_grad_()
    torch.cuda.synchronize(gpu)
    with torch.cuda.stream(stream):
        y_local = layer(x_local)
        y_local.backward(g_local)
    torch.cuda.synchronize(gpu)

    y, x_grad = torch.roll(x, (2, -3), (1, 2)), torch.roll(g, (-2, 3), (1, 2))
    _check("output", y_local, split_tensor(y, SPEC, mesh), 0.0, mesh)
    _check("input grad", x_local.grad, split_tensor(x_grad, SPEC, mesh), 0.0, mesh)


@pytest.mark.dist(2)
@pytest.mark.parametrize("strided", [False, True])
@pytest.mark.parametrize("comm", MPI_COMMS)
def test_exchange_waits_for_queued_work(gpu, stream, comm, strided):
    """The data is still being written, and the buffer zeroed, when MPI gets them."""
    require_transport(comm, gpu)
    if strided and comm == "mpi":
        pytest.skip("comm='mpi' receives into contiguous buffers only")
    rank, group = dist.get_rank(), dist.group.WORLD
    busy = torch.rand(2048, 2048, device=gpu)
    data, buffer = torch.zeros(2, 512, 64, 2, device=gpu).unbind(-1)
    if not strided:
        data, buffer = data.contiguous(), buffer.contiguous()
    torch.cuda.synchronize(gpu)
    with torch.cuda.stream(stream):
        for _ in range(20):
            busy = busy @ busy
            busy /= busy.max()
        data.fill_(rank + 1)
        if rank == 0:
            buffer.zero_()
        select_comm_1d(CommOp(comm))(
            data, buffer, direction=1, group=group, async_op=False
        )
        got = buffer.clone()
    torch.cuda.synchronize(gpu)
    assert all_ranks_ok(bool((got == 2 - rank).all()), CPU, group)


@pytest.mark.dist
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("window", [2, -2], ids=["forward", "backward"])
@pytest.mark.parametrize("comm", MPI_COMMS)
def test_column_major_halo_is_exchanged(gpu, stream, comm, window, dtype):
    """``torch.roll`` returns row-major tensors, so call the exchange itself."""
    require_transport(comm, gpu)
    rank, group = dist.get_rank(), dist.group.WORLD
    base = torch.arange(60, device=gpu).reshape(3, 4, 5)
    x = column_major((base + 10 * rank).to(dtype))
    halo = (..., slice(0, 2) if window > 0 else slice(-2, None))
    expected = x.clone()
    source = (rank - 1 if window > 0 else rank + 1) % group.size()
    expected[halo] = (base + 10 * source).to(dtype)[halo]
    torch.cuda.synchronize(gpu)
    with torch.cuda.stream(stream):
        got = exchange_halo_1d(x, 2, window, group, select_comm_1d(CommOp(comm)))
    torch.cuda.synchronize(gpu)
    assert all_ranks_ok(torch.equal(got, expected), CPU, group)


def test_every_mpi_transport_is_covered():
    assert {op.value for op in MPI_TRANSPORTS} == set(MPI_COMMS)
