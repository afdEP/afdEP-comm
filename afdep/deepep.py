# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the AFD plugin project
"""AFD role endpoints over the pinned DeepEP V2 ElasticBuffer.

Adapted from afd-plugin 1198c52, deepep_m2n/{buffer,layout}.py. DeepEP's expert
numbering stays uniform (Attention ranks keep empty expert blocks); the transport
is specialized for the FFN and Attention roles while preserving its credits.
Model code, quantization and expert computation stay with the caller.
"""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field
from typing import TYPE_CHECKING, Literal

from ._build import load_deepep, source_digest

if TYPE_CHECKING:
    from collections.abc import Iterator

    import torch
    import torch.distributed as dist

MAX_RANKS = 1024
MAX_LOGICAL_EXPERTS = 2048
MAX_EXPERTS_PER_RANK = 256
MAX_TOP_K = 32
HIDDEN_ALIGNMENT = 256
FP8_GROUP_SIZE = 128
MIN_COMM_SMS = 4
DEFAULT_COMM_SM_FRACTION = 24 / 132
HYBRID_DEFAULT_QPS = 129
DIRECT_DEFAULT_QPS = 17
INT32_MAX = (1 << 31) - 1
# Several Buffers in one process each need a communication stream of their own.
# The native runtime reads this when a Buffer is constructed. ``Lanes`` sets it
# while it constructs its Buffers; a caller constructing them itself sets it to
# "1" on every rank before the first one.
PER_BUFFER_COMM_STREAM_ENV = "AFD_DEEPEP_PER_BUFFER_COMM_STREAM"


def per_domain_layout(
    world_size: int, ffn_ranks: int, ffn_ranks_per_domain: int
) -> int:
    """NVLink domains of a per-domain FFN prefix; 1 for the global prefix [0, F).

    With ffn_ranks_per_domain f > 0, each of the D = ffn_ranks / f domains holds
    world_size / D ranks, of which local ranks [0, f) are FFN: FFN index j is rank
    (j // f) * (world_size / D) + j % f. DeepEP numbers ranks domain by domain.
    """
    f = ffn_ranks_per_domain
    if type(f) is not int or f < 0:
        raise ValueError("ffn_ranks_per_domain must be a nonnegative integer")
    if f == 0:
        return 1
    if ffn_ranks % f or world_size % (ffn_ranks // f):
        raise ValueError(
            "ffn_ranks_per_domain must split ffn_ranks into domains of the group"
        )
    return ffn_ranks // f


@dataclass(frozen=True)
class Config:
    """Real expert ownership and fixed allocation capacity, FFN ranks first.

    FFN ranks are ranks [0, ffn_ranks), or with ``ffn_ranks_per_domain`` f the first
    f ranks of each of the ffn_ranks / f NVLink domains (see ``per_domain_layout``).
    ``do_expand`` is DeepEP's dispatch argument and selects the FFN receive rows:
    True for expert-major, False for token-major (replies stay BF16).
    """

    capacity_tokens_per_rank: int
    hidden_size: int
    num_experts: int
    top_k: int
    ffn_ranks: int
    attention_ranks: int
    expert_alignment: int = 128
    payload: Literal["bf16", "fp8"] = "bf16"
    allow_hybrid_mode: bool = True
    num_sms: int = 0
    num_qps: int = 0
    rdma_traffic_class: int = 0
    cpu_timeout_s: int = 120
    gpu_timeout_s: int = 120
    ffn_ranks_per_domain: int = 0
    do_expand: bool = True

    def __post_init__(self) -> None:
        for name in (
            "capacity_tokens_per_rank",
            "hidden_size",
            "num_experts",
            "top_k",
            "ffn_ranks",
            "attention_ranks",
            "expert_alignment",
            "cpu_timeout_s",
            "gpu_timeout_s",
        ):
            value = getattr(self, name)
            if type(value) is not int or not 0 < value < INT32_MAX:
                raise ValueError(f"{name} must be a positive int32 integer")
        for name in ("num_sms", "num_qps"):
            value = getattr(self, name)
            if type(value) is not int or not 0 <= value < INT32_MAX:
                raise ValueError(f"{name} must be a nonnegative int32 integer")
        if type(self.allow_hybrid_mode) is not bool:
            raise ValueError("allow_hybrid_mode must be a boolean")
        if (
            type(self.rdma_traffic_class) is not int
            or not 0 <= self.rdma_traffic_class <= 255
        ):
            raise ValueError("rdma_traffic_class must be an integer in [0,255]")
        if self.hidden_size % HIDDEN_ALIGNMENT:
            raise ValueError("hidden_size must be a multiple of 256")
        if self.num_experts % self.ffn_ranks:
            raise ValueError("num_experts must divide evenly across FFN ranks")
        per_domain_layout(self.world_size, self.ffn_ranks, self.ffn_ranks_per_domain)
        if self.top_k > min(MAX_TOP_K, self.num_experts):
            raise ValueError("top_k must be <=32 and <=num_experts")
        if self.payload not in {"bf16", "fp8"}:
            raise ValueError("payload must be 'bf16' or 'fp8'")
        if not isinstance(self.do_expand, bool):
            raise ValueError("do_expand must be a bool")
        if (
            self.world_size > MAX_RANKS
            or self.logical_experts > MAX_LOGICAL_EXPERTS
            or self.experts_per_rank > MAX_EXPERTS_PER_RANK
        ):
            raise ValueError(
                "expert topology exceeds the pinned DeepEP workspace bounds"
            )
        if self.receive_rows(self.capacity_tokens_per_rank) > INT32_MAX:
            raise ValueError("receive capacity exceeds int32 indexing")

    @property
    def world_size(self) -> int:
        return self.ffn_ranks + self.attention_ranks

    @property
    def experts_per_rank(self) -> int:
        return self.num_experts // self.ffn_ranks

    @property
    def logical_experts(self) -> int:
        """DeepEP's uniform expert blocks, including unused Attention slots."""
        return self.world_size * self.experts_per_rank

    def is_ffn(self, rank: int) -> bool:
        domain_size, local_ffn = self._layout
        return rank % domain_size < local_ffn

    def role_rank(self, rank: int) -> int:
        """FFN index (owner of real experts [index*E, (index+1)*E)) or source index."""
        domain_size, local_ffn = self._layout
        domain, local = divmod(rank, domain_size)
        if local < local_ffn:
            return domain * local_ffn + local
        return domain * (domain_size - local_ffn) + local - local_ffn

    def ffn_rank(self, index: int) -> int:
        """The rank of FFN index ``index``."""
        domain_size, local_ffn = self._layout
        return index // local_ffn * domain_size + index % local_ffn

    def logical_ids(self, ids: torch.Tensor) -> torch.Tensor:
        """DeepEP's logical expert IDs for real ones (-1 stays -1)."""
        domain_size, local_ffn = self._layout
        domain_experts = local_ffn * self.experts_per_rank
        attention_experts = (domain_size - local_ffn) * self.experts_per_rank
        # Operators only, so this also maps plain ints: -1 gets no offset.
        return ids + (ids >= 0) * (ids // domain_experts) * attention_experts

    @property
    def _layout(self) -> tuple[int, int]:
        domains = per_domain_layout(
            self.world_size, self.ffn_ranks, self.ffn_ranks_per_domain
        )
        return self.world_size // domains, self.ffn_ranks // domains

    def receive_rows(self, bucket: int) -> int:
        """FFN receive rows for one bucket: only Attention ranks send."""
        if not self.do_expand:
            # One row per (token, FFN rank): each source sends a token at most once.
            return self.attention_ranks * bucket
        return self._receive_rows(self.attention_ranks, bucket)

    def _receive_rows(self, sources: int, bucket: int) -> int:
        rows = sources * bucket * min(self.top_k, self.experts_per_rank)
        rows += (self.expert_alignment - 1) * self.experts_per_rank
        return (
            (rows + self.expert_alignment - 1)
            // self.expert_alignment
            * self.expert_alignment
        )


@dataclass(frozen=True)
class DispatchHandle:
    """Opaque dispatch receipt. Retain it unchanged through the matching reply."""

    num_experts: int
    num_max_tokens_per_rank: int
    num_sms: int
    topk_idx: torch.Tensor = field(repr=False)
    psum_num_recv_tokens_per_scaleup_rank: torch.Tensor = field(repr=False)
    recv_src_metadata: torch.Tensor = field(repr=False)
    token_metadata_at_forward: torch.Tensor | None = field(repr=False)
    channel_linked_list: torch.Tensor | None = field(repr=False)
    recv_shape: tuple[int, int]
    _owner: object = field(repr=False)
    # The receive layout of this exchange; combine replies in the same one.
    expanded: bool = True


@dataclass(frozen=True)
class ReceiveResult:
    """FFN receive rows, routing and device prefix sums; padding is unspecified.

    Expert-major layout (``expanded``): one row per (token, local expert), grouped by
    expert; ``recv_topk_weights`` is ``[rows]`` and ``recv_topk_idx`` is None.
    Token-major layout: one row per received token; ``recv_topk_idx`` holds its local
    expert IDs (``-1``: held elsewhere) and ``recv_topk_weights`` its ``[rows, top_k]``
    weights, to be ignored where the ID is -1. Rows from ``recv_token_count`` on are
    padding: their IDs are -1, their weights and ``recv_x`` unspecified.
    """

    recv_x: torch.Tensor
    recv_scale: torch.Tensor | None
    recv_topk_weights: torch.Tensor
    recv_count_psum: torch.Tensor
    recv_counts_host: list[int]
    handle: DispatchHandle
    recv_topk_idx: torch.Tensor | None = None

    @property
    def receipt(self) -> DispatchHandle:
        return self.handle

    @property
    def expanded(self) -> bool:
        return self.handle.expanded

    @property
    def recv_token_count(self) -> torch.Tensor:
        """Device ``[1]`` int32 count of received tokens (read-only receipt view).

        In token-major layout rows ``[0, count)`` are live; in expert-major layout
        it counts the tokens before expansion.
        """
        psum = self.handle.psum_num_recv_tokens_per_scaleup_rank
        last = psum.shape[0]
        return psum[last - 1 : last]


class ElasticBuffer:
    """DeepEP V2 facade with explicitly owned NCCL bootstrap.

    Each instance owns one native communicator and ElasticBuffer. The caller
    owns the CPU Gloo group and must collectively call close/destroy outside
    CUDA capture. No process-global communicator registry or environment changes.
    EP_DISABLE_GIN=1 is an application choice for a single NVLink domain.

    With ``ffn_ranks`` it is afdEP-comm's AFD transport: FFN ranks [0, ffn_ranks)
    receive and reply, the others send. With ``ffn_ranks_per_domain`` f too, the FFN
    ranks are the first f of every NVLink domain (``per_domain_layout``) and dispatch
    takes real expert IDs [0, ffn_ranks * experts per rank), which it translates.
    Without ``ffn_ranks``, it is DeepEP V2 as upstream ships it, a symmetric group,
    which is how FastAFD's DeepEP M2N runs AFD (the baseline in benchmarks/fastafd.py).
    """

    def __init__(
        self,
        *,
        group: dist.ProcessGroup,
        capacity_tokens_per_rank: int,
        hidden_size: int,
        num_experts: int,
        top_k: int,
        allow_hybrid_mode: bool,
        rdma_traffic_class: int,
        cpu_timeout_s: int,
        gpu_timeout_s: int,
        use_fp8_dispatch: bool = False,
        num_sms: int = 0,
        num_qps: int = 0,
        ffn_ranks: int | None = None,
        ffn_ranks_per_domain: int = 0,
    ) -> None:
        # Intentional optional imports: configuration/package inspection stays CPU-only.
        import torch
        import torch.distributed as dist

        self._torch, self._dist, self._group = torch, dist, group
        self.rank, self.world_size = group.rank(), group.size()
        self.capacity_tokens_per_rank = capacity_tokens_per_rank
        self.num_experts, self.hidden_size, self.top_k = num_experts, hidden_size, top_k
        self.allow_hybrid_mode, self._fp8 = allow_hybrid_mode, use_fp8_dispatch
        self.ffn_ranks, afd = ffn_ranks, ffn_ranks is not None
        self.ffn_ranks_per_domain, self._domain_size = ffn_ranks_per_domain, 0
        self._owner, self._pending, self._closed = object(), None, False
        settings = {
            "capacity": capacity_tokens_per_rank,
            "hidden": hidden_size,
            "experts": num_experts,
            "top_k": top_k,
            "hybrid": allow_hybrid_mode,
            "traffic_class": rdma_traffic_class,
            "cpu_timeout": cpu_timeout_s,
            "gpu_timeout": gpu_timeout_s,
            "fp8": use_fp8_dispatch,
            "num_sms": num_sms,
            "num_qps": num_qps,
            "ffn_ranks": ffn_ranks,
            "ffn_ranks_per_domain": ffn_ranks_per_domain,
        }
        error, module, device_sms = None, None, 0
        try:
            if not dist.is_initialized() or str(dist.get_backend(group)) != "gloo":
                raise ValueError(
                    "DeepEP bootstrap requires an initialized CPU Gloo group"
                )
            if self.world_size < 2 or not 0 <= self.rank < self.world_size:
                raise ValueError(
                    "DeepEP requires a valid group with at least two ranks"
                )
            for key in (
                "capacity",
                "hidden",
                "experts",
                "top_k",
                "cpu_timeout",
                "gpu_timeout",
            ):
                if type(settings[key]) is not int or not 0 < settings[key] < INT32_MAX:
                    raise ValueError(f"{key} must be a positive int32 integer")
            for key in ("num_sms", "num_qps"):
                if type(settings[key]) is not int or not 0 <= settings[key] < INT32_MAX:
                    raise ValueError(f"{key} must be a nonnegative int32 integer")
            if (
                type(allow_hybrid_mode) is not bool
                or type(use_fp8_dispatch) is not bool
            ):
                raise ValueError("hybrid and FP8 settings must be booleans")
            if ffn_ranks is not None and (
                type(ffn_ranks) is not int or not 0 < ffn_ranks < self.world_size
            ):
                raise ValueError("ffn_ranks must leave positive FFN and source ranks")
            if ffn_ranks_per_domain and not afd:
                raise ValueError("ffn_ranks_per_domain requires ffn_ranks")
            domains = per_domain_layout(
                self.world_size, ffn_ranks or 0, ffn_ranks_per_domain
            )
            self._domain_size = self.world_size // domains
            if (
                type(rdma_traffic_class) is not int
                or not 0 <= rdma_traffic_class <= 255
            ):
                raise ValueError("rdma_traffic_class must be an integer in [0,255]")
            if hidden_size % HIDDEN_ALIGNMENT or top_k > min(MAX_TOP_K, num_experts):
                raise ValueError(
                    "hidden must divide by 256; top_k must be <=32 and <=experts"
                )
            if num_experts % self.world_size:
                raise ValueError("num_experts must divide evenly over the group")
            if afd and top_k > ffn_ranks * (num_experts // self.world_size):
                raise ValueError("top_k exceeds the real FFN expert count")
            if (
                self.world_size > MAX_RANKS
                or num_experts > MAX_LOGICAL_EXPERTS
                or num_experts // self.world_size > MAX_EXPERTS_PER_RANK
                or self.world_size * capacity_tokens_per_rank * top_k > INT32_MAX
            ):
                raise ValueError(
                    "dimensions exceed the pinned DeepEP workspace/index bounds"
                )
            if (
                not torch.cuda.is_available()
                or torch.cuda.is_current_stream_capturing()
            ):
                raise RuntimeError(
                    "Create DeepEP buffers on CUDA, outside graph capture"
                )
            self.device = torch.cuda.current_device()
            device_sms = torch.cuda.get_device_properties(
                self.device
            ).multi_processor_count
            if num_sms > device_sms:
                raise ValueError("num_sms exceeds the selected device SM count")
            module = load_deepep()
        except Exception as exc:
            error = f"{type(exc).__name__}: {exc}"
        records = self._gather(
            {
                "settings": settings,
                "source": source_digest(),
                "error": error,
                "sms": device_sms,
                "disable_gin": os.environ.get("EP_DISABLE_GIN", "0"),
            }
        )
        failures = [
            f"rank {i}: {r['error']}" for i, r in enumerate(records) if r["error"]
        ]
        if failures:
            raise RuntimeError("DeepEP preflight failed: " + "; ".join(failures))
        for key in ("settings", "source", "disable_gin"):
            if any(r[key] != records[0][key] for r in records):
                raise ValueError(f"Every DeepEP rank must use the same {key}")
        self._module = module
        self._resolved_num_sms = num_sms or max(
            MIN_COMM_SMS,
            round(min(r["sms"] for r in records) * DEFAULT_COMM_SM_FRACTION),
        )
        self.num_allocated_qps = num_qps or (
            HYBRID_DEFAULT_QPS if allow_hybrid_mode else DIRECT_DEFAULT_QPS
        )
        self.topk_idx_dtype = module.topk_idx_t
        ids = self._gather(
            module.get_local_nccl_unique_id() if self.rank == 0 else None
        )
        self._nccl_comm = int(
            module.create_nccl_comm(ids[0], self.world_size, self.rank)
        )
        error = None
        try:
            self.physical_domain = tuple(
                module.get_physical_domain_size(self._nccl_comm)
            )
            if self.physical_domain[0] > 1 and records[0]["disable_gin"] == "1":
                raise ValueError(
                    "Multiple NVLink domains require GIN; EP_DISABLE_GIN=1 is set"
                )
            # The layout must be the physical one. One domain is the global prefix,
            # which the native buffer runs as such.
            native_per_domain = (
                ffn_ranks_per_domain if self._domain_size < self.world_size else 0
            )
            if ffn_ranks_per_domain and self.physical_domain != (
                self.world_size // self._domain_size,
                self._domain_size,
            ):
                domains = self.world_size // self._domain_size
                raise ValueError(
                    f"ffn_ranks_per_domain needs {domains} NVLink domains of "
                    f"{self._domain_size} ranks, found {self.physical_domain[0]} "
                    f"of {self.physical_domain[1]}"
                )
            self.num_buffer_bytes = int(
                module.calculate_elastic_buffer_size(
                    self._nccl_comm,
                    capacity_tokens_per_rank + 1,
                    hidden_size,
                    top_k,
                    use_fp8_dispatch,
                    allow_hybrid_mode,
                    True,
                    # Role-sized inboxes: only sources write FFN dispatch regions
                    # and only FFN ranks write Attention combine regions.
                    ffn_ranks if afd else 0,
                    native_per_domain,
                )
            )
            native_args = (
                self.rank,
                self.world_size,
                self._nccl_comm,
                self.num_buffer_bytes,
                False,
                allow_hybrid_mode,
                True,
                True,
                rdma_traffic_class,
                self.num_allocated_qps,
                cpu_timeout_s,
                gpu_timeout_s,
                True,
            )
            afd_args = [ffn_ranks] if afd else []
            if native_per_domain:
                afd_args.append(native_per_domain)
        except Exception as exc:
            error = exc
        # The native constructor is collective, so every rank raises here together
        # when one cannot enter it. Ceiling: a failure inside it is still one-sided.
        reports = self._gather(f"{type(error).__name__}: {error}" if error else "")
        failures = [f"rank {i}: {e}" for i, e in enumerate(reports) if e]
        if failures:
            module.destroy_nccl_comm(self._nccl_comm)
            self._closed = True
            raise error or RuntimeError(
                "DeepEP construction failed: " + "; ".join(failures)
            )
        try:
            self._runtime = module.ElasticBuffer(*native_args, *afd_args)
        except Exception:
            module.destroy_nccl_comm(self._nccl_comm)
            self._closed = True
            raise
        self.logical_domain = tuple(self._runtime.get_logical_domain_size())
        self.num_scaleout_ranks, self.num_scaleup_ranks = self.logical_domain
        torch.cuda.synchronize(self.device)
        dist.barrier(group=group)
        self._runtime.barrier(True, False)
        torch.cuda.synchronize(self.device)
        # Count-first dispatch changes the wire protocol (afdep_suites.hpp), so every
        # rank must latch the same configuration: mixed role-kernel runs set
        # AFDEP_PAYLOAD_FIRST=1 on every rank. Checked once every workspace is ready,
        # so the collective close is safe.
        count_first = self._gather(tuple(self._runtime.get_afd_count_first_config()))
        if any(value != count_first[0] for value in count_first):
            self.close()
            raise ValueError(
                "Every DeepEP rank must use the same count-first configuration"
            )
        # The native constructor latches the screen arm unchecked (one rank throwing
        # there would leave its peers in the collective window registration); every
        # rank sees the same gathered value, so every rank rejects it here together.
        if count_first[0][1] not in ("full", "source"):
            self.close()
            raise ValueError("AFDEP_COUNT_FIRST_ARM must be full or source")
        # So do the sparse directional hybrid parts, as each rank resolves them
        # (role-local shape controls can turn them off on one role only), the
        # mixed-role F and the FP8 combine replies the native buffer latched.
        sparse = self._gather(tuple(self._runtime.get_afd_sparse_hybrid_config()))
        if any(value != sparse[0] for value in sparse):
            self.close()
            raise ValueError(
                "Every DeepEP rank must use the same hybrid configuration "
                "(AFDEP_HYBRID_FP8_COMBINE*, AFDEP_MIXED_HYBRID, AFDEP_UNION_HYBRID "
                "and AFDEP_SHARED_* controls)"
            )
        # Lossy FP8 combine replies across NVLink domains (AFDEP_HYBRID_FP8_COMBINE=1),
        # for buckets of at least fp8_combine_min_bucket tokens.
        self.fp8_combine = bool(sparse[0][4])
        self.fp8_combine_min_bucket = int(sparse[0][5])

    def _is_ffn(self, rank: int) -> bool:
        if self.ffn_ranks is None:
            return False
        local_ffn = self.ffn_ranks * self._domain_size // self.world_size
        return rank % self._domain_size < local_ffn

    def _gather(self, value) -> list:
        values = [None] * self._group.size()
        self._dist.all_gather_object(values, value, group=self._group)
        return values

    @property
    def comm_stream(self) -> torch.cuda.Stream:
        return self._runtime.get_comm_stream()

    def _check_live(self) -> None:
        if self._closed:
            raise RuntimeError("DeepEP buffer is closed")
        if self._torch.cuda.current_device() != self.device:
            raise RuntimeError("DeepEP buffer used on a different CUDA device")

    def _num_sms(self) -> int:
        return self._resolved_num_sms

    def _num_qps(self, num_sms: int) -> int:
        multiplier = 16 if self.allow_hybrid_mode else 1
        return min(num_sms * multiplier + 1, self.num_allocated_qps)

    def dispatch(
        self,
        x: torch.Tensor,
        x_scale: torch.Tensor | None,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        *,
        bucket: int,
        expert_alignment: int,
        do_cpu_sync: bool,
        expand: bool = True,
    ) -> ReceiveResult:
        """Dispatch; retain the handle through combine.

        ``expand=True`` is DeepEP's expanded (expert-major) receive. ``expand=False``
        receives one row per token with its local expert IDs (AFD transport only).
        Every rank passes the same value.
        """
        self._check_live()
        if self._pending is not None:
            raise RuntimeError("Complete the previous exchange before dispatch")
        if type(bucket) is not int or not 0 < bucket <= self.capacity_tokens_per_rank:
            raise ValueError("bucket must be positive and within capacity")
        if type(expert_alignment) is not int or expert_alignment < 1:
            raise ValueError("expert_alignment must be a positive integer")
        if type(do_cpu_sync) is not bool:
            raise ValueError("do_cpu_sync must be a boolean")
        if type(expand) is not bool:
            raise ValueError("expand must be a boolean")
        if not expand and self.ffn_ranks is None:
            raise ValueError("token-major receive requires the AFD transport")
        if do_cpu_sync and self._torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "Host receive counts are unavailable during CUDA capture"
            )
        if x.shape[0] > bucket:
            raise ValueError("source input exceeds its bucket")
        if self._is_ffn(self.rank) and x.shape[0]:
            raise ValueError("FFN ranks cannot originate tokens")
        num_sms = self._num_sms()
        result = self._runtime.dispatch(
            x.contiguous(),
            x_scale,
            topk_ids.to(self.topk_idx_dtype).contiguous(),
            topk_weights.float().contiguous(),
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            bucket,
            self.num_experts,
            expert_alignment,
            num_sms,
            self._num_qps(num_sms),
            None,
            None,
            False,  # async_with_compute_stream
            False,  # allocate_on_comm_stream
            True,  # do_handle_copy
            do_cpu_sync,
            expand,  # do_expand
            True,  # use_tma_aligned_col_major_sf
        )
        (
            recv_x,
            recv_scale,
            recv_ids,
            recv_weights,
            copied_ids,
            counts,
            rank_psum,
            expert_psum,
            src_metadata,
            _,
            forward_metadata,
            channel_links,
            _,
        ) = result
        if x_scale is not None and recv_scale is None:
            raise RuntimeError("DeepEP dispatch did not return activation scales")
        if not expand and recv_ids is None:
            raise RuntimeError("DeepEP token-major dispatch did not return expert IDs")
        handle = DispatchHandle(
            self.num_experts,
            bucket,
            num_sms,
            copied_ids,
            rank_psum,
            src_metadata,
            forward_metadata,
            channel_links,
            tuple(recv_x.shape),
            self._owner,
            expand,
        )
        self._pending = handle
        return ReceiveResult(
            recv_x,
            recv_scale,
            recv_weights,
            expert_psum,
            list(counts),
            handle,
            None if expand else recv_ids,
        )

    def combine(
        self, expert_output: torch.Tensor, handle: DispatchHandle, *, view: bool = False
    ) -> torch.Tensor:
        """Sum already-weighted rows into their original token order.

        Rows are in the layout the handle's dispatch received: expert rows, or one
        row per token already summed over its local experts.
        ``view=True`` may return a strided view of the registered transport buffer
        (one FFN rank in one NVLink domain); it is valid until the next dispatch.
        """
        self._check_live()
        if handle._owner is not self._owner or handle is not self._pending:
            raise ValueError("Handle does not belong to this pending exchange")
        if tuple(expert_output.shape) != handle.recv_shape:
            raise ValueError("Expert output must match its dispatch receive shape")
        combined, _, _ = self._runtime.combine(
            expert_output.contiguous(),
            None,
            None,
            None,
            handle.recv_src_metadata,
            handle.topk_idx,
            handle.psum_num_recv_tokens_per_scaleup_rank,
            handle.token_metadata_at_forward,
            handle.channel_linked_list,
            handle.num_experts,
            handle.num_max_tokens_per_rank,
            handle.num_sms,
            self._num_qps(handle.num_sms),
            None,
            None,
            False,  # async_with_compute_stream
            False,  # allocate_on_comm_stream
            handle.expanded,  # use_expanded_layout
            view,
        )
        self._pending = None
        return combined

    def close(self) -> None:
        """Collective, outside capture, after all pairs finish; group stays alive."""
        if self._closed:
            return
        self._check_live()
        if self._torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Close DeepEP buffers outside CUDA graph capture")
        if any(self._gather(self._pending is not None)):
            raise RuntimeError(
                "Finish every rank's pending exchange before collective close"
            )
        self._torch.cuda.synchronize(self.device)
        self._dist.barrier(group=self._group)
        self._runtime.destroy()
        self._module.destroy_nccl_comm(self._nccl_comm)
        self._closed = True

    destroy = close


class Buffer:
    """AFD roles over ElasticBuffer (FFN ranks per ``Config``), one in-flight exchange.

    This is the integration API. Hold several exchanges in flight (DBO micro-batches)
    with ``Lanes``, one Buffer each over the same group; see docs/api.md,
    "Several Buffers on one group".

    Route only real experts [0,num_experts), with -1 for unused choices and no
    duplicate expert per token. Pass prequantized FP8 plus FP32 block128 scales,
    or BF16. Expert rows must be weighted exactly once before worker_reply.

    All ranks use the same bucket and read_host_counts policy per exchange.
    Capture complete role pairs with read_host_counts=False. Captured allocations
    retain stable graph-pool addresses; source shapes still specialize captures.
    Constructor/close are collective CPU operations outside capture. The caller
    owns the Gloo group and must keep payload/metadata alive through GPU use.
    """

    def __init__(self, *, group: dist.ProcessGroup, config: Config) -> None:
        # Roles must agree as well as the native uniform expert count.
        import torch.distributed as dist

        self.config = config
        configs = [None] * group.size()
        dist.all_gather_object(configs, asdict(config), group=group)
        if any(value != configs[0] for value in configs):
            raise ValueError("Every AFD rank must use the same Config")
        if group.size() != config.world_size:
            raise ValueError("group size does not match the configured AFD topology")
        self.rank = group.rank()
        self.role: Literal["ffn", "attention"] = (
            "ffn" if config.is_ffn(self.rank) else "attention"
        )
        self.role_rank = config.role_rank(self.rank)
        self.transport = self._open_transport(group)
        self.physical_domain = self.transport.physical_domain
        self.logical_domain = self.transport.logical_domain
        self._check_receive_layout()
        self.num_buffer_bytes = self.transport.num_buffer_bytes
        self.topk_idx_dtype = self.transport.topk_idx_dtype
        # FP8 replies quantize expert rows; token-major replies stay BF16.
        self.fp8_combine = self.transport.fp8_combine and config.do_expand
        self.fp8_combine_min_bucket = (
            self.transport.fp8_combine_min_bucket if self.fp8_combine else 0
        )
        self._torch, self.device = self.transport._torch, self.transport.device
        self._payload_dtype = (
            self._torch.float8_e4m3fn
            if config.payload == "fp8"
            else self._torch.bfloat16
        )
        self._allocate_role_storage()

    def _open_transport(self, group: dist.ProcessGroup) -> ElasticBuffer:
        config = self.config
        return ElasticBuffer(
            group=group,
            capacity_tokens_per_rank=config.capacity_tokens_per_rank,
            hidden_size=config.hidden_size,
            num_experts=config.logical_experts,
            top_k=config.top_k,
            allow_hybrid_mode=config.allow_hybrid_mode,
            rdma_traffic_class=config.rdma_traffic_class,
            cpu_timeout_s=config.cpu_timeout_s,
            gpu_timeout_s=config.gpu_timeout_s,
            use_fp8_dispatch=config.payload == "fp8",
            num_sms=config.num_sms,
            num_qps=config.num_qps,
            ffn_ranks=config.ffn_ranks,
            ffn_ranks_per_domain=config.ffn_ranks_per_domain,
        )

    def _check_receive_layout(self) -> None:
        """Token-major receive runs on the AFD transport with BF16 replies.

        Every rank sees the same transport and reply format, so every rank
        closes (a collective) and raises together.
        """
        if self.config.do_expand:
            return
        error = None
        if self.transport.ffn_ranks is None:
            error = "do_expand=False requires the AFD transport"
        elif self.physical_domain[0] > 1 and self.transport.fp8_combine:
            error = (
                "do_expand=False replies are BF16 across NVLink domains; "
                "unset AFDEP_HYBRID_FP8_COMBINE"
            )
        if error is not None:
            self.transport.close()
            raise ValueError(error)

    def _source_output_rows(self) -> int:
        """Rows of the source's zero combine input: Attention ranks receive none."""
        return 0

    def _allocate_role_storage(self) -> None:
        torch, c = self._torch, self.config
        device = torch.device("cuda", self.device)
        self._zero_output = None
        if self.role == "attention":
            self._zero_output = torch.zeros(
                (self._source_output_rows(), c.hidden_size),
                dtype=torch.bfloat16,
                device=device,
            )
        else:
            self._empty_x = torch.empty(
                (0, c.hidden_size), dtype=self._payload_dtype, device=device
            )
            self._empty_ids = torch.empty(
                (0, c.top_k), dtype=self.topk_idx_dtype, device=device
            )
            self._empty_weights = torch.empty(
                (0, c.top_k), dtype=torch.float32, device=device
            )
            self._empty_scale = (
                torch.empty(
                    (0, c.hidden_size // FP8_GROUP_SIZE),
                    dtype=torch.float32,
                    device=device,
                )
                if c.payload == "fp8"
                else None
            )

    def _check_role(self, role: str) -> None:
        self.transport._check_live()
        if self.role != role:
            raise RuntimeError(f"This operation requires the {role} role")

    def _tensor(
        self, tensor: torch.Tensor, dtype, shape: tuple[int, ...], *, contiguous=True
    ) -> None:
        if (
            not tensor.is_cuda
            or tensor.get_device() != self.device
            or tensor.dtype != dtype
            or tuple(tensor.shape) != shape
            or (contiguous and not tensor.is_contiguous())
        ):
            raise ValueError(
                "Payload tensor dtype, shape, device or contiguity mismatch"
            )

    @property
    def comm_stream(self) -> torch.cuda.Stream:
        return self.transport.comm_stream

    def wait_times(self) -> tuple[int, int]:
        """Return (waits, nanoseconds) this rank spent waiting for the other role.

        An Attention rank waits in `source_collect` and an FFN rank in
        `worker_receive`. Both values are cumulative since construction and are
        measured inside the kernel. The read does not wait for work in flight.
        Layouts without the directed exit (several NVLink domains) return zeros.
        """
        self.transport._check_live()
        dispatch, combine, dispatch_ns, combine_ns = (
            self.transport._runtime.get_afd_wait_times()
        )
        if self.role == "ffn":
            return dispatch, dispatch_ns
        return combine, combine_ns

    def source_dispatch(
        self,
        x: torch.Tensor,
        ids: torch.Tensor,
        weights: torch.Tensor,
        x_scale: torch.Tensor | None = None,
        *,
        bucket: int,
        read_host_counts: bool = False,
    ) -> None:
        """Publish prequantized activations and real expert IDs; no casts/copies."""
        self._check_role("attention")
        c, torch = self.config, self._torch
        if x.ndim != 2:
            raise ValueError("source input must have shape [tokens,hidden]")
        n = x.shape[0]
        self._tensor(x, self._payload_dtype, (n, c.hidden_size))
        self._tensor(ids, self.topk_idx_dtype, (n, c.top_k))
        self._tensor(weights, torch.float32, (n, c.top_k))
        if (x_scale is not None) != (c.payload == "fp8"):
            raise ValueError("FP8 dispatch requires FP32 block128 scales")
        if x_scale is not None:
            self._tensor(
                x_scale,
                torch.float32,
                (n, c.hidden_size // FP8_GROUP_SIZE),
                contiguous=False,
            )
        self.transport.dispatch(
            x,
            x_scale,
            ids,
            weights,
            bucket=bucket,
            expert_alignment=c.expert_alignment,
            do_cpu_sync=read_host_counts,
            expand=c.do_expand,
        )

    def worker_receive(
        self, *, bucket: int, read_host_counts: bool = False
    ) -> ReceiveResult:
        """Participate with zero source tokens and receive rows in the configured
        layout: expert-major, or one row per token with its local expert IDs."""
        self._check_role("ffn")
        return self.transport.dispatch(
            self._empty_x,
            self._empty_scale,
            self._empty_ids,
            self._empty_weights,
            bucket=bucket,
            expert_alignment=self.config.expert_alignment,
            do_cpu_sync=read_host_counts,
            expand=self.config.do_expand,
        )

    def source_collect(self, *, view: bool = False) -> torch.Tensor:
        """Return the native BF16 token output without an extra output copy.

        With ``view=True`` and one FFN rank in one NVLink domain, the result is a
        strided view of the registered combine inbox: no reduce kernel runs, and it
        stays valid only until the next ``source_dispatch`` on this Buffer. Other
        layouts return the ordinary result.
        """
        self._check_role("attention")
        handle = self.transport._pending
        if handle is None:
            raise RuntimeError("source_collect requires a matching dispatch")
        assert self._zero_output is not None
        return self.transport.combine(
            self._zero_output[: handle.recv_shape[0]], handle, view=view
        )

    def worker_reply(self, rows: torch.Tensor, receipt: DispatchHandle) -> None:
        """Reply with BF16 rows weighted exactly once by recv_topk_weights.

        Expert-major layout: one row per expert row. Token-major layout: one row per
        received token, the sum of its local experts' weighted outputs; padding rows are
        ignored.
        """
        self._check_role("ffn")
        self._tensor(rows, self._torch.bfloat16, receipt.recv_shape)
        self.transport.combine(rows, receipt)

    def close(self) -> None:
        self.transport.close()
        self._zero_output = None


class Lanes:
    """Several Buffers on one group, one in-flight exchange each.

    ``lanes[i]`` is an ordinary Buffer with its own communicator, registered
    storage, pending receipt and communication stream, so an exchange waiting on
    one lane does not hold up another. Every rank asks for the same number of
    lanes and uses them in the same order; which exchange runs on which lane is
    the caller's. Constructor and close are collective, outside capture.
    """

    def __init__(self, *, group: dist.ProcessGroup, config: Config, lanes: int) -> None:
        import torch.distributed as dist

        if type(lanes) is not int or lanes < 1:
            raise ValueError("lanes must be a positive int")
        counts = [None] * group.size()
        dist.all_gather_object(counts, lanes, group=group)
        if any(count != lanes for count in counts):
            raise ValueError("Every AFD rank must use the same number of lanes")
        # One lane keeps the process-wide communication stream, as a lone Buffer does.
        previous = os.environ.get(PER_BUFFER_COMM_STREAM_ENV)
        if lanes > 1:
            os.environ[PER_BUFFER_COMM_STREAM_ENV] = "1"
        buffers: list[Buffer] = []
        try:
            for _ in range(lanes):
                buffers.append(Buffer(group=group, config=config))
            streams = [buffer.comm_stream for buffer in buffers]
            if any(a == b for i, a in enumerate(streams) for b in streams[i + 1 :]):
                raise RuntimeError("Lanes must not share a communication stream")
        except BaseException:
            # Free the lanes already built; the caller never receives them. Close
            # is collective, so this completes only where every rank failed alike.
            for buffer in reversed(buffers):
                try:
                    buffer.close()
                except Exception:
                    pass  # Report the construction error, not the cleanup's.
            raise
        finally:
            if previous is None:
                os.environ.pop(PER_BUFFER_COMM_STREAM_ENV, None)
            else:
                os.environ[PER_BUFFER_COMM_STREAM_ENV] = previous
        self._buffers = tuple(buffers)

    def __len__(self) -> int:
        return len(self._buffers)

    def __getitem__(self, lane: int) -> Buffer:
        return self._buffers[lane]

    def __iter__(self) -> Iterator[Buffer]:
        return iter(self._buffers)

    def close(self) -> None:
        for buffer in reversed(self._buffers):
            buffer.close()


# Names used by the earlier (v0) reuse connector. They alias the current implementation.
DeepEPBuffer = Buffer
DeepEPConfig = Config
