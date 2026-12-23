import pytest
import torch

from jigsaw.gather import gather_1d_results
from jigsaw.modules import roll
from tests.mpi_transport import MPI_COMMS, require_transport
from tests.parity import ShardSpec, assert_close, split_tensor

pytestmark = [pytest.mark.dist_required]


class TestDistributedRoll:
    @pytest.mark.dist(4)
    def test_dist_roll_init(
        self, device: torch.device, process_mesh_dict_2x2: dict
    ) -> None:
        """Test forward pass of 1d distributed roll."""
        b, x, y, c = 1, 6, 4, 24
        x_data = torch.randn(b, x, y, c, device=device)
        roll_jigsaw = roll.DistributedRoll(
            shifts=(x // 2, y // 2),
            dims=(1, 2),
            distributed_dims=(2,),
            spatial_groups=(process_mesh_dict_2x2["row"],),
            device=device,
            dtype=torch.float32,
        )
        assert isinstance(roll_jigsaw, roll.DistributedRoll)

        torch.manual_seed(process_mesh_dict_2x2["model"].rank())
        # let x data be: [B, x, y, C]
        dist_forward = roll_jigsaw(x_data)
        ref_x = gather_1d_results(x_data, process_mesh_dict_2x2, pm_key="row", dim=-2)
        ref_roll = torch.roll(ref_x, shifts=(x // 2, y // 2), dims=(1, 2))
        y_gathered = gather_1d_results(
            dist_forward, process_mesh_dict_2x2, pm_key="row", dim=-2
        )

        assert_close(
            "roll forward",
            y_gathered,
            ref_roll,
            1e-4,
            1e-5,
            device,
            process_mesh_dict_2x2["model"],
        )

        roll_jigsaw = roll.DistributedRoll(
            shifts=(-(x // 2), -(y // 2)),
            dims=(1, 2),
            distributed_dims=(2,),
            spatial_groups=(process_mesh_dict_2x2["row"],),
            device=device,
            dtype=torch.float32,
        )
        roll_around = roll_jigsaw(dist_forward)
        assert_close(
            "roll round-trip",
            roll_around,
            x_data,
            1e-8,
            1e-5,
            device,
            process_mesh_dict_2x2["model"],
        )

    @pytest.mark.dist(8)
    def test_dist_roll_init_8(
        self, device: torch.device, process_mesh_dict_4x2: dict
    ) -> None:
        """Test forward pass of 1d distributed roll."""

        b, x, y, c = 1, 2, 2, 1
        x_data = torch.randn(b, x, y, c, device=device)
        roll_jigsaw = roll.DistributedRoll(
            shifts=(x, y),
            dims=(1, 2),
            distributed_dims=(2,),
            spatial_groups=(process_mesh_dict_4x2["row"],),
            device=device,
            dtype=torch.float32,
        )
        assert isinstance(roll_jigsaw, roll.DistributedRoll)

        torch.manual_seed(process_mesh_dict_4x2["model"].rank())
        # let x data be: [B, x, y, C]
        ref_x = gather_1d_results(x_data, process_mesh_dict_4x2, pm_key="row", dim=-2)
        dist_forward = roll_jigsaw(x_data)

        ref_roll = torch.roll(ref_x, shifts=(x, y), dims=(1, 2))
        y_gathered = gather_1d_results(
            dist_forward, process_mesh_dict_4x2, pm_key="row", dim=-2
        )
        assert_close(
            "roll forward",
            y_gathered,
            ref_roll,
            1e-4,
            1e-5,
            device,
            process_mesh_dict_4x2["model"],
        )

        roll_jigsaw = roll.DistributedRoll(
            shifts=(-x, -y),
            dims=(1, 2),
            distributed_dims=(2,),
            spatial_groups=(process_mesh_dict_4x2["row"],),
            device=device,
            dtype=torch.float32,
        )
        roll_around = roll_jigsaw(dist_forward)
        assert_close(
            "roll round-trip",
            roll_around,
            x_data,
            1e-8,
            1e-5,
            device,
            process_mesh_dict_4x2["model"],
        )

    @pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
    @pytest.mark.parametrize("batch", [1, 2], ids=["contiguous", "strided"])
    @pytest.mark.parametrize(
        "comm", ["all_to_all", "isend", "batch_isend_irecv", *MPI_COMMS]
    )
    @pytest.mark.parametrize(
        "mesh_name, distributed",
        [
            pytest.param(
                "process_mesh_dict_1x2", {2: "col"}, marks=pytest.mark.dist(2)
            ),
            pytest.param(
                "process_mesh_dict_2x2",
                {1: "row", 2: "col"},
                marks=pytest.mark.dist(4),
            ),
            pytest.param(
                "process_mesh_dict_4x2",
                {1: "row", 2: "col"},
                marks=pytest.mark.dist(8),
            ),
        ],
    )
    def test_every_comm_matches_torch(
        self,
        device: torch.device,
        request: pytest.FixtureRequest,
        mesh_name: str,
        distributed: dict[int, str],
        comm: str,
        batch: int,
        dtype: torch.dtype,
    ) -> None:
        """Forward and backward; a batch of 1 makes the halo along dim 1 contiguous."""
        require_transport(comm, device)
        mesh = request.getfixturevalue(mesh_name)
        spec = ShardSpec(row=1, col=2)
        shifts, dims = (2, -3), (1, 2)
        # Own generator: every rank draws the same global tensors.
        gen = torch.Generator(device=device).manual_seed(0)
        x, g = torch.randn(
            2, batch, 8, 8, 3, device=device, dtype=dtype, generator=gen
        ).unbind()
        layer = roll.DistributedRoll(
            shifts=shifts,
            dims=dims,
            distributed_dims=tuple(distributed),
            spatial_groups=tuple(mesh[axis] for axis in distributed.values()),
            device=device,
            dtype=dtype,
            config=roll.RollConfig(device, comm=comm),
        )
        x_local = split_tensor(x, spec, mesh).requires_grad_()
        y_local = layer(x_local)
        y_local.backward(split_tensor(g, spec, mesh))

        y, x_grad = torch.roll(x, shifts, dims), torch.roll(g, (-2, 3), dims)
        for name, got, expected in [
            ("output", y_local.detach(), y),
            ("input grad", x_local.grad, x_grad),
        ]:
            expected = split_tensor(expected, spec, mesh)
            assert_close(name, got, expected, 0.0, 0.0, device, mesh["model"])
