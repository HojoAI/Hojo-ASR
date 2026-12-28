"""连续批处理的 beam search 解码器：flash-attn KV cache + CUDA Graph。

KV 按 ``[层, 槽位*beam, max_cache_len, kv_heads, head_dim]`` 预分配。一条语音占一个槽位
（``num_beams`` 行），各槽位独立预填充、独立推进、独立结束。某个槽位结束后，调度方可以
马上把下一条语音预填充进去，其余槽位照常解码。解码图的宽度固定为 ``num_slots*num_beams``，
空闲槽位也参与计算，但写在位置 0，结果丢弃。

beam 选择、repetition penalty、停止条件与 transformers 4.57 的
``generate(num_beams=..., early_stopping=False)`` 一致，区别只是步数按槽位各自计。
停止判断留在 GPU 上：结束的槽位就地冻结，不需要逐步读回 CPU；调度方隔几步调一次
``collect`` 取回已经结束的槽位。
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from flash_attn import flash_attn_varlen_func, flash_attn_with_kvcache

from .kv_reorder import reorder_kv

NEG = -1.0e9


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def _rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    return x * cos + _rotate_half(x) * sin


# 下面几个函数和 transformers 里 Qwen3 的写法逐行对应，打开 compile_ops 时交给 torch.compile
# 融合成少数几个 kernel；解码每层原本有十几个逐元素小 kernel。
def _rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    dtype = x.dtype
    xf = x.to(torch.float32)
    xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    return weight * xf.to(dtype)


def _add_rms_norm(x: torch.Tensor, delta: torch.Tensor, weight: torch.Tensor, eps: float):
    x = x + delta
    return x, _rms_norm(x, weight, eps)


def _qkv_norm_rope(
    qkv: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    eps: float,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
):
    q, k, v = qkv.split([num_heads * head_dim, num_kv_heads * head_dim, num_kv_heads * head_dim], dim=-1)
    q = _rope(_rms_norm(q.unflatten(-1, (num_heads, head_dim)), q_weight, eps), cos, sin)
    k = _rope(_rms_norm(k.unflatten(-1, (num_kv_heads, head_dim)), k_weight, eps), cos, sin)
    return q, k, v.unflatten(-1, (num_kv_heads, head_dim)).contiguous()


def _silu_mul(gate_up: torch.Tensor, intermediate: int) -> torch.Tensor:
    gate, up = gate_up.split([intermediate, intermediate], dim=-1)
    return F.silu(gate) * up


def _gather_beams(tensor: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
    while index.ndim < tensor.ndim:
        index = index.unsqueeze(-1)
    return torch.take_along_dim(tensor, index, dim=1)


class ContinuousBeamEngine:
    def __init__(
        self,
        model: torch.nn.Module,
        num_slots: int,
        num_beams: int,
        max_cache_len: int,
        max_new_tokens: int,
        eos_token_id: int | list[int] | tuple[int, ...] | None = None,
        repetition_penalty: float = 1.0,
        length_penalty: float = 1.0,
        use_cuda_graph: bool = True,
        compile_ops: bool = True,
    ):
        if num_slots < 1 or num_beams < 1:
            raise ValueError("num_slots、num_beams 至少为 1")
        if max_new_tokens < 1 or max_cache_len < 2:
            raise ValueError("max_new_tokens 至少为 1，max_cache_len 至少为 2")

        devices = {p.device for p in model.parameters()}
        if len(devices) != 1 or next(iter(devices)).type != "cuda":
            raise RuntimeError("模型需要完整放在同一张 CUDA 卡上")
        self.model = model.eval()
        self.device = next(iter(devices))
        self.dtype = next(model.parameters()).dtype
        if self.dtype not in (torch.float16, torch.bfloat16):
            raise RuntimeError("flash-attn 只支持 float16 / bfloat16")

        backbone = model.model
        self.layers = list(backbone.layers)
        self.embed = model.get_input_embeddings()
        self.rotary = backbone.rotary_emb
        self.norm = backbone.norm
        self.lm_head = model.get_output_embeddings()

        config = model.config
        if hasattr(config, "get_text_config"):
            config = config.get_text_config(decoder=True)
        self.num_heads = int(config.num_attention_heads)
        self.num_kv_heads = int(config.num_key_value_heads)
        head_dim = getattr(config, "head_dim", None)
        self.head_dim = int(head_dim or config.hidden_size // config.num_attention_heads)
        self.hidden_size = int(self.embed.weight.shape[1])
        self.vocab = int(self.lm_head.weight.shape[0])
        self.scale = float(self.layers[0].self_attn.scaling)
        self.intermediate = int(self.layers[0].mlp.gate_proj.weight.shape[0])
        self._fuse_weights()

        if compile_ops:
            import torch._inductor.config as inductor_config

            # 中间结果按 eager 的 dtype 舍入，融合前后数值一致
            inductor_config.emulate_precision_casts = True
            compile_fn = lambda fn: torch.compile(fn, dynamic=True, fullgraph=True)
        else:
            compile_fn = lambda fn: fn
        self._rms = compile_fn(_rms_norm)
        self._add_rms = compile_fn(_add_rms_norm)
        self._qkv = compile_fn(_qkv_norm_rope)
        self._act = compile_fn(_silu_mul)

        self.num_slots = int(num_slots)
        self.num_beams = int(num_beams)
        self.rows = self.num_slots * self.num_beams
        self.max_cache_len = int(max_cache_len)
        self.max_new_tokens = int(max_new_tokens)
        self.rp = float(repetition_penalty)
        self.lp = float(length_penalty)
        self.use_cuda_graph = bool(use_cuda_graph)

        dev = self.device
        if eos_token_id is None:
            self.eos = None
        elif isinstance(eos_token_id, int):
            self.eos = torch.tensor([eos_token_id], dtype=torch.long, device=dev)
        else:
            self.eos = torch.tensor(list(eos_token_id), dtype=torch.long, device=dev)
        n_eos = 0 if self.eos is None else int(self.eos.numel())
        self.fill = int(self.eos[0]) if self.eos is not None else 0
        self.keep = max(2, 1 + n_eos) * self.num_beams

        S, B, M = self.num_slots, self.num_beams, self.max_new_tokens
        num_layers = len(self.layers)
        # K、V 叠在一块连续内存里，重排一次 kernel 处理完
        self.kv = torch.zeros(
            (2 * num_layers, self.rows, self.max_cache_len, self.num_kv_heads, self.head_dim),
            dtype=self.dtype,
            device=dev,
        )
        self.k_cache = self.kv[:num_layers]
        self.v_cache = self.kv[num_layers:]

        self.tokens = torch.zeros(self.rows, dtype=torch.long, device=dev)
        self.position = torch.zeros(self.rows, dtype=torch.long, device=dev)
        self.cache_seqlens = torch.zeros(self.rows, dtype=torch.int32, device=dev)
        self.logits = torch.zeros(self.rows, self.vocab, dtype=self.dtype, device=dev)

        self.row_len = torch.zeros(self.rows, dtype=torch.long, device=dev)
        self.row_index = torch.arange(self.rows, device=dev)
        self.beam_ids = torch.arange(B, device=dev)
        self.beam_base = torch.arange(S, device=dev).unsqueeze(1) * B
        self.steps_range = torch.arange(M, device=dev)

        self.running_seq = torch.full((S, B, M), self.fill, dtype=torch.long, device=dev)
        self.running_scores = torch.zeros(S, B, dtype=torch.float32, device=dev)
        self.done_seq = torch.full((S, B, M), self.fill, dtype=torch.long, device=dev)
        self.done_scores = torch.full((S, B), NEG, dtype=torch.float32, device=dev)
        self.done_len = torch.zeros(S, B, dtype=torch.long, device=dev)
        self.is_done = torch.zeros(S, B, dtype=torch.bool, device=dev)
        self.improvable = torch.zeros(S, dtype=torch.bool, device=dev)
        self.cur = torch.zeros(S, dtype=torch.long, device=dev)
        self.alive = torch.zeros(S, dtype=torch.bool, device=dev)
        self.slot_max_new = torch.zeros(S, dtype=torch.long, device=dev)
        self.init_scores = torch.full((B,), NEG, dtype=torch.float32, device=dev)
        self.init_scores[0] = 0.0
        self.top_beam_mask = torch.zeros(self.keep, dtype=torch.bool, device=dev)
        self.top_beam_mask[:B] = True

        # CPU 侧的槽位记账：占用状态、已推进步数、最大生成长度。
        # GPU 上的 cur 不会超过这里的步数，用它给重排和 penalty 定窗口，不需要同步。
        self._busy = [False] * S
        self._steps = [0] * S
        self._limit = [0] * S

        self.graph: torch.cuda.CUDAGraph | None = None
        if self.use_cuda_graph:
            self._capture()

    # ------------------------------------------------------------------ 槽位
    @property
    def max_prompt_len(self) -> int:
        return self.max_cache_len - 1

    def free_slots(self) -> list[int]:
        return [s for s in range(self.num_slots) if not self._busy[s]]

    def num_busy(self) -> int:
        return sum(self._busy)

    # ------------------------------------------------------------------ 前向
    def _fuse_weights(self) -> None:
        """q/k/v 和 gate/up 各拼成一个矩阵，少发 GEMM。原 Linear 改成指向拼接矩阵的切片，不多占显存。"""
        q_dim = self.num_heads * self.head_dim
        kv_dim = self.num_kv_heads * self.head_dim
        self.layer_weights = []
        for layer in self.layers:
            attn, mlp = layer.self_attn, layer.mlp
            linears = (attn.q_proj, attn.k_proj, attn.v_proj, attn.o_proj, mlp.gate_proj, mlp.up_proj, mlp.down_proj)
            if any(linear.bias is not None for linear in linears):
                raise RuntimeError("只支持不带 bias 的 Qwen3 线性层")
            with torch.no_grad():
                w_qkv = torch.cat((attn.q_proj.weight, attn.k_proj.weight, attn.v_proj.weight))
                w_gate_up = torch.cat((mlp.gate_proj.weight, mlp.up_proj.weight))
                attn.q_proj.weight.data = w_qkv[:q_dim]
                attn.k_proj.weight.data = w_qkv[q_dim : q_dim + kv_dim]
                attn.v_proj.weight.data = w_qkv[q_dim + kv_dim :]
                mlp.gate_proj.weight.data = w_gate_up[: self.intermediate]
                mlp.up_proj.weight.data = w_gate_up[self.intermediate :]
            self.layer_weights.append(
                (
                    layer.input_layernorm.weight,
                    w_qkv,
                    attn.q_norm.weight,
                    attn.k_norm.weight,
                    attn.o_proj.weight,
                    layer.post_attention_layernorm.weight,
                    w_gate_up,
                    mlp.down_proj.weight,
                )
            )
        self.eps = float(self.layers[0].input_layernorm.variance_epsilon)
        self.final_norm_weight = self.norm.weight
        self.final_eps = float(self.norm.variance_epsilon)
        if self.lm_head.bias is not None:
            raise RuntimeError("只支持不带 bias 的 lm_head")

    def _layers_forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, attend) -> torch.Tensor:
        """跑完所有层，返回过了最后一层 norm 的隐状态。``attend(层号, q, k, v)`` 负责 attention 和写 KV。"""
        count = len(self.layer_weights)
        h = self._rms(x, self.layer_weights[0][0], self.eps)
        for index, (_, w_qkv, q_w, k_w, w_o, ln2, w_gate_up, w_down) in enumerate(self.layer_weights):
            q, k, v = self._qkv(
                F.linear(h, w_qkv), q_w, k_w, cos, sin, self.eps,
                self.num_heads, self.num_kv_heads, self.head_dim,
            )
            out = attend(index, q, k, v)
            x, h = self._add_rms(x, F.linear(out.reshape(out.shape[0], -1), w_o), ln2, self.eps)
            mlp = F.linear(self._act(F.linear(h, w_gate_up), self.intermediate), w_down)
            if index + 1 < count:
                x, h = self._add_rms(x, mlp, self.layer_weights[index + 1][0], self.eps)
            else:
                x, h = self._add_rms(x, mlp, self.final_norm_weight, self.final_eps)
        return h

    def _forward_decode(self) -> None:
        n = self.rows
        x = self.embed(self.tokens)
        cos, sin = self.rotary(x, self.position.view(n, 1))

        def attend(index, q, k, v):
            out = flash_attn_with_kvcache(
                q.unsqueeze(1),
                self.k_cache[index],
                self.v_cache[index],
                k=k.unsqueeze(1),
                v=v.unsqueeze(1),
                cache_seqlens=self.cache_seqlens,
                softmax_scale=self.scale,
                causal=True,
            )
            return out.squeeze(1)

        h = self._layers_forward(x, cos, sin, attend)
        self.logits.copy_(F.linear(h, self.lm_head.weight))

    def _capture(self) -> None:
        with torch.cuda.device(self.device):
            self._capture_on_device()

    def _capture_on_device(self) -> None:
        self.tokens.zero_()
        self.position.zero_()
        self.cache_seqlens.zero_()
        with torch.no_grad():
            # 先在默认流上跑一遍，torch.compile 的编译不要发生在捕获流上
            self._forward_decode()
            torch.cuda.synchronize(self.device)
            warmup = torch.cuda.Stream(device=self.device)
            warmup.wait_stream(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(warmup):
                for _ in range(3):
                    self._forward_decode()
            torch.cuda.current_stream(self.device).wait_stream(warmup)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=warmup):
                self._forward_decode()
        torch.cuda.synchronize(self.device)

    def _decode(self) -> None:
        if self.graph is None:
            self._forward_decode()
        else:
            self.graph.replay()

    @torch.no_grad()
    def prefill(self, slots: list[int], prompts: list[torch.Tensor]) -> None:
        """把 ``prompts[i]``（形状 ``[len_i, hidden]``）预填充进空闲槽位 ``slots[i]``。"""
        if len(slots) != len(prompts) or not slots:
            raise ValueError("slots 与 prompts 数量要相同且非空")
        if len(set(slots)) != len(slots) or any(self._busy[s] for s in slots):
            raise ValueError(f"槽位 {slots} 有重复或仍被占用")
        lengths = [int(p.shape[0]) for p in prompts]
        if min(lengths) < 1 or max(lengths) > self.max_prompt_len:
            raise ValueError(f"prompt 长度应在 1..{self.max_prompt_len}，实际 {lengths}")

        dev, B = self.device, self.num_beams
        n = len(slots)
        x = torch.cat([p.to(device=dev, dtype=self.dtype) for p in prompts], dim=0)
        total = x.shape[0]
        slot_t = torch.tensor(slots, dtype=torch.long, device=dev)
        len_t = torch.tensor(lengths, dtype=torch.long, device=dev)
        cu = torch.zeros(n + 1, dtype=torch.int32, device=dev)
        cu[1:] = len_t.cumsum(dim=0)
        seg = torch.repeat_interleave(torch.arange(n, device=dev), len_t, output_size=total)
        pos = torch.arange(total, device=dev) - cu[:-1].long()[seg]
        # 每个 token 的 K/V 写到它所在槽位的全部 beam 行，按 [行*max_cache_len + 位置] 摊平后 index_copy
        dst = ((slot_t[seg].unsqueeze(1) * B + self.beam_ids) * self.max_cache_len + pos.unsqueeze(1)).reshape(-1)
        token_elems = self.num_kv_heads * self.head_dim
        num_layers = len(self.layers)
        max_len = max(lengths)

        cos, sin = self.rotary(x.unsqueeze(0), pos.unsqueeze(0))
        cos = cos[0].unsqueeze(1)
        sin = sin[0].unsqueeze(1)

        def attend(index, q, k, v):
            for cache, new in ((self.kv[index], k), (self.kv[num_layers + index], v)):
                flat = cache.view(self.rows * self.max_cache_len, token_elems)
                flat.index_copy_(0, dst, new.reshape(total, 1, token_elems).expand(total, B, token_elems).reshape(-1, token_elems))
            return flash_attn_varlen_func(
                q, k, v, cu, cu, max_len, max_len, softmax_scale=self.scale, causal=True
            )

        h = self._layers_forward(x, cos, sin, attend)
        last = h[cu[1:].long() - 1]
        slot_rows = (slot_t.unsqueeze(1) * B + self.beam_ids).reshape(-1)
        self.logits[slot_rows] = F.linear(last, self.lm_head.weight).repeat_interleave(B, dim=0)
        self.row_len[slot_rows] = len_t.repeat_interleave(B)

        self.running_seq[slot_t] = self.fill
        self.done_seq[slot_t] = self.fill
        self.running_scores[slot_t] = self.init_scores
        self.done_scores[slot_t] = NEG
        self.done_len[slot_t] = 0
        self.is_done[slot_t] = False
        self.improvable[slot_t] = True
        self.cur[slot_t] = 0
        self.alive[slot_t] = True
        limits = [min(self.max_new_tokens, self.max_cache_len - length) for length in lengths]
        self.slot_max_new[slot_t] = torch.tensor(limits, dtype=torch.long, device=dev)
        for slot, limit in zip(slots, limits):
            self._busy[slot] = True
            self._steps[slot] = 0
            self._limit[slot] = limit

    # ------------------------------------------------------------------ 解码一步
    @torch.no_grad()
    def step(self) -> None:
        """所有在跑的槽位各推进一个 token：beam 选择 → KV 重排 → 解码图。"""
        busy = [s for s in range(self.num_slots) if self._busy[s]]
        if not busy:
            return
        hist = max(min(self._steps[s], self._limit[s] - 1) for s in busy)
        S, B, V, M = self.num_slots, self.num_beams, self.vocab, self.max_new_tokens
        cur, alive = self.cur, self.alive

        # HF 的 beam search 把 repetition penalty 加在 log-softmax 上，greedy（beam 1）加在原始 logits 上
        scores = self.logits.view(S, B, V).float()
        if B == 1:
            scores = self._repetition_penalty(scores, hist)
        logp = torch.log_softmax(scores, dim=-1)
        if B > 1:
            logp = self._repetition_penalty(logp, hist)

        total = (logp + self.running_scores.unsqueeze(-1)).reshape(S, B * V)
        top_scores, top_index = torch.topk(total, k=self.keep)
        src_beam = top_index // V
        token = top_index % V
        write_pos = cur.clamp(max=M - 1)
        cand_seq = _gather_beams(self.running_seq, src_beam)
        cand_seq.scatter_(2, write_pos.view(S, 1, 1).expand(S, self.keep, 1), token.unsqueeze(-1))

        if self.eos is not None:
            hits = torch.isin(token, self.eos)
        else:
            hits = torch.zeros_like(token, dtype=torch.bool)
        hits = hits | (cur + 1 >= self.slot_max_new).unsqueeze(1)

        live_scores = top_scores + hits.float() * NEG
        next_index = torch.topk(live_scores, k=B)[1]
        running_seq = _gather_beams(cand_seq, next_index)
        running_scores = _gather_beams(live_scores, next_index)
        parent = _gather_beams(src_beam, next_index)

        just_done = hits & self.top_beam_mask
        norm = (cur + 1).float().pow(self.lp).unsqueeze(1)
        cand_norm = top_scores / norm
        cand_norm = cand_norm + (~self.improvable).float().unsqueeze(1) * NEG
        cand_norm = cand_norm + (~just_done).float() * NEG
        merged_scores = torch.cat((self.done_scores, cand_norm), dim=1)
        merged_index = torch.topk(merged_scores, k=B)[1]
        done_seq = _gather_beams(torch.cat((self.done_seq, cand_seq), dim=1), merged_index)
        done_scores = _gather_beams(merged_scores, merged_index)
        cand_len = (cur + 1).unsqueeze(1).expand(S, self.keep)
        done_len = _gather_beams(torch.cat((self.done_len, cand_len), dim=1), merged_index)
        is_done = _gather_beams(torch.cat((self.is_done, just_done), dim=1), merged_index)

        best_running = running_scores[:, :1] / norm
        worst_done = torch.where(
            is_done, done_scores.min(dim=1, keepdim=True)[0], torch.full_like(done_scores, NEG)
        )
        improvable = self.improvable & (best_running > worst_done).any(dim=-1)
        finished = ~improvable | hits.all(dim=-1)
        still = alive & ~finished

        a2, a3 = alive.unsqueeze(1), alive.view(S, 1, 1)
        next_token = running_seq.gather(2, write_pos.view(S, 1, 1).expand(S, B, 1)).reshape(-1)
        cur_row = cur.repeat_interleave(B)
        row_alive = still.repeat_interleave(B)
        parent = torch.where(a2, parent, self.beam_ids)

        self.running_seq.copy_(torch.where(a3, running_seq, self.running_seq))
        self.running_scores.copy_(torch.where(a2, running_scores, self.running_scores))
        self.done_seq.copy_(torch.where(a3, done_seq, self.done_seq))
        self.done_scores.copy_(torch.where(a2, done_scores, self.done_scores))
        self.done_len.copy_(torch.where(a2, done_len, self.done_len))
        self.is_done.copy_(torch.where(a2, is_done, self.is_done))
        self.improvable.copy_(torch.where(alive, improvable, self.improvable))

        if B > 1 and hist > 0:
            self._reorder(parent, cur_row, row_alive, hist)

        position = torch.where(row_alive, self.row_len + cur_row, 0)
        self.tokens.copy_(torch.where(row_alive, next_token, self.fill))
        self.position.copy_(position)
        self.cache_seqlens.copy_(position)
        self.cur.copy_(torch.where(alive, cur + 1, cur))
        self.alive.copy_(still)
        self._decode()
        for slot in busy:
            self._steps[slot] += 1

    def _repetition_penalty(self, scores: torch.Tensor, hist: int) -> torch.Tensor:
        """已生成过的 token：负分乘 ``rp``，正分除 ``rp``。只看每个槽位前 ``cur`` 个 token。"""
        if self.rp == 1.0 or hist == 0:
            return scores
        S, B, V = scores.shape
        prev = self.running_seq[:, :, :hist]
        # 还没生成到的位置指向第 V 列这个哑元，scatter 不会碰到真实词表
        seen_index = torch.where(self.steps_range[:hist] < self.cur.view(S, 1, 1), prev, V)
        seen = torch.zeros(S, B, V + 1, dtype=torch.bool, device=self.device)
        seen.scatter_(2, seen_index, True)
        penalized = torch.where(scores < 0, scores * self.rp, scores / self.rp)
        return torch.where(seen[..., :V], penalized, scores)

    def _reorder(
        self, parent: torch.Tensor, cur_row: torch.Tensor, row_alive: torch.Tensor, hist: int
    ) -> None:
        """每行换成父 beam 已生成部分的 KV。prompt 部分各 beam 相同，不用动。"""
        src = (self.beam_base + parent).reshape(-1)
        count = torch.where(row_alive & (src != self.row_index), cur_row, 0)
        reorder_kv(self.kv, src, self.row_len, count, hist)

    # ------------------------------------------------------------------ 取结果
    @torch.no_grad()
    def collect(self) -> dict[int, list[int]]:
        """读回已结束的槽位并释放，返回 ``{槽位: 最优序列 token}``。会同步一次 GPU。"""
        busy = [s for s in range(self.num_slots) if self._busy[s]]
        if not busy:
            return {}
        packed = torch.cat(
            (self.alive.long().unsqueeze(1), self.done_len[:, :1], self.done_seq[:, 0]), dim=1
        ).cpu()
        finished: dict[int, list[int]] = {}
        for slot in busy:
            if bool(packed[slot, 0]):
                continue
            length = int(packed[slot, 1])
            finished[slot] = packed[slot, 2 : 2 + length].tolist()
            self._busy[slot] = False
        return finished

    @torch.no_grad()
    def warmup(self, prompt_len: int = 64) -> None:
        """跑一次预填充 + 一步解码，把 flash-attn varlen 等首次开销挪到计时之外。"""
        slot = self.free_slots()[0]
        prompt = torch.zeros(min(prompt_len, self.max_prompt_len), self.hidden_size, device=self.device)
        self.prefill([slot], [prompt])
        self.step()
        self.alive[slot] = False
        self._busy[slot] = False
        torch.cuda.synchronize(self.device)
