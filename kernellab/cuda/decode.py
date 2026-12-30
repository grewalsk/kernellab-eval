"""A fixed-capacity decode graph. All live sequence lengths remain GPU inputs."""

import torch
import torch.nn.functional as F

from ..spec import LabError


def rotate(x, cos, sin):
    lo, hi = x.chunk(2, dim=-1)
    return x * cos + torch.cat((-hi, lo), dim=-1) * sin


class Decode:
    """Reusable one-step buffers for one batch size and KV capacity."""

    def __init__(self, backend, plan, batch, capacity, ops=None, *, capture=True, packed=None):
        self.backend = backend
        self.plan = plan
        self.batch = batch
        self.capacity = capacity
        self.ops = ops or {}
        self.packed = packed
        device = backend.device
        model = backend.model.model
        layers = len(model.layers)
        self.token = torch.zeros((batch, 1), device=device, dtype=torch.long)
        self.start = torch.zeros((batch,), device=device, dtype=torch.long)
        self.slot = torch.zeros((1,), device=device, dtype=torch.long)
        self.positions = torch.arange(capacity, device=device)
        self.memory = torch.zeros(
            (layers, 2, batch, backend.kv, capacity, backend.dim),
            device=device,
            dtype=backend.dtype,
        )
        cos, sin = model.rotary_emb(model.embed_tokens(self.token[:1]), self.positions[None, :])
        self.angles = cos[0].contiguous(), sin[0].contiguous()
        if self.angles[0].shape != (capacity, backend.dim):
            raise LabError("Expected full head rotation")
        self.graph = None
        self.parts = []
        if self.plan.attention == "sliced" and self.batch != 1:
            raise LabError("Dynamic key lengths require one sequence")
        if capture:
            self._capture()

    def _capture(self):
        stream = torch.cuda.Stream(device=self.backend.device)
        stream.wait_stream(torch.cuda.current_stream(self.backend.device))
        with torch.cuda.stream(stream):
            for _ in range(3):
                self.slot.zero_()
                self._step(1)
        stream.synchronize()
        self.slot.zero_()
        if self.plan.attention == "sliced":
            self._capture_parts(stream)
        else:
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=stream):
                self.scores = self._step()
        torch.cuda.synchronize(self.backend.device)
        self.clear()

    def clear(self):
        self.memory.zero_()
        self.token.zero_()
        self.start.zero_()
        self.slot.zero_()
        if self.graph is not None or self.parts:
            self.scores.zero_()

    def _attend(self, q, k, v, mask, length):
        b = self.backend
        g = b.heads // b.kv
        if self.plan.attention == "sliced":
            q = q.view(1, b.heads, 1, b.dim)
            k = k[:, :, :length].contiguous()
            v = v[:, :, :length].contiguous()
            z = F.scaled_dot_product_attention(q, k, v, enable_gqa=g > 1, scale=b.dim**-0.5)
            return z.reshape(1, 1, b.heads * b.dim)
        if self.plan.attention == "grouped":
            q = q.view(self.batch, b.kv, g, b.dim)
        elif self.plan.attention == "sdpa":
            k = k.repeat_interleave(g, dim=1)
            v = v.repeat_interleave(g, dim=1)
            q = q.view(self.batch, b.heads, 1, b.dim)
        else:
            raise LabError("Unrecognized CUDA attention layout")
        z = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=False)
        return z.reshape(self.batch, 1, b.heads * b.dim)

    def _norm(self, layer, h):
        return self.ops["rms"](layer, h) if "rms" in self.ops else layer(h)

    def _positions(self):
        pos = self.slot - self.start
        return tuple(table.index_select(0, pos)[:, None, :] for table in self.angles)

    def _project(self, i, h, cos, sin):
        b = self.backend
        layer = b.model.model.layers[i]
        a = layer.self_attn
        z = self._norm(layer.input_layernorm, h)
        if self.packed is None:
            q, k, v = a.q_proj(z), a.k_proj(z), a.v_proj(z)
        else:
            dims = (b.heads * b.dim, b.kv * b.dim, b.kv * b.dim)
            q, k, v = F.linear(z, *self.packed.qkv[i]).split(dims, dim=-1)
        q = q.view(self.batch, b.heads, b.dim)
        k = k.view(self.batch, b.kv, b.dim)
        v = v.view(self.batch, b.kv, b.dim)
        keys, values = self.memory[i].unbind(0)
        if "rotary" in self.ops:
            q = self.ops["rotary"](q, k, v, cos, sin, self.slot, keys, values)
        else:
            q = rotate(q, cos, sin)
            keys.index_copy_(2, self.slot, rotate(k, cos, sin).unsqueeze(2))
            values.index_copy_(2, self.slot, v.unsqueeze(2))
        return q

    def _residual(self, i, h, context):
        layer = self.backend.model.model.layers[i]
        h = h + layer.self_attn.o_proj(context)
        z = self._norm(layer.post_attention_layernorm, h)
        mlp = layer.mlp
        if self.packed is not None and self.packed.mlp:
            gate, up = F.linear(z, *self.packed.mlp[i]).chunk(2, dim=-1)
        elif "swiglu" in self.ops:
            gate, up = mlp.gate_proj(z), mlp.up_proj(z)
        else:
            return h + mlp(z)
        act = self.ops["swiglu"](gate, up) if "swiglu" in self.ops else mlp.act_fn(gate) * up
        return h + mlp.down_proj(act)

    def _choose(self, h):
        m = self.backend.model
        scores = m.lm_head(self._norm(m.model.norm, h))[:, -1, :]
        self.token.copy_(scores.argmax(-1, keepdim=True))
        self.slot.add_(1)
        return scores

    def _step(self, length=None):
        model = self.backend.model.model
        cos, sin = self._positions()
        mask = (self.positions[None, :] >= self.start[:, None]) & (
            self.positions[None, :] <= self.slot
        )
        mask = mask[:, None, None, :]
        h = model.embed_tokens(self.token)
        for i in range(len(model.layers)):
            q = self._project(i, h, cos, sin)
            k, v = self.memory[i].unbind(0)
            h = self._residual(i, h, self._attend(q, k, v, mask, length))
        return self._choose(h)

    def _capture_parts(self, stream):
        # One graph between successive attention calls. Native SDPA still sees the
        # exact, growing key length and an unpadded single-query layout at replay.
        model = self.backend.model.model
        self.head_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.head_graph, stream=stream):
            self.cos, self.sin = self._positions()
            h = model.embed_tokens(self.token)
            q = self._project(0, h, self.cos, self.sin)
        for i in range(len(model.layers)):
            context = torch.zeros_like(h)
            next_graph = torch.cuda.CUDAGraph()
            # Retain all cross-graph input addresses. No graph pool aliasing.
            self.parts.append((h, q, context, *self.memory[i].unbind(0), next_graph))
            with torch.cuda.graph(next_graph, stream=stream):
                h = self._residual(i, h, context)
                if i + 1 < len(model.layers):
                    q = self._project(i + 1, h, self.cos, self.sin)
                else:
                    self.scores = self._choose(h)

    def _replay_parts(self, length):
        self.head_graph.replay()
        for _, q, context, k, v, block in self.parts:
            context.copy_(self._attend(q, k, v, None, length))
            block.replay()
        return self.scores

    def run(self, seqs, limit, stats, on_first, inspect=None):
        b = self.backend
        scores, cache, mask = b.prefill(seqs)
        n = mask.shape[1]
        if len(seqs) != self.batch or n + limit > self.capacity:
            raise LabError("Decode shape exceeds the captured graph")
        self.start.copy_(n - mask.sum(-1))
        self.slot.fill_(n)
        for i, layer in enumerate(cache.layers):
            self.memory[i, 0, :, :, :n].copy_(layer.keys)
            self.memory[i, 1, :, :, :n].copy_(layer.values)
        del cache
        self.token.copy_(scores.argmax(-1, keepdim=True))
        results = [[] for _ in seqs]
        alive = [True] * len(seqs)
        for raw in range(limit):
            if raw:
                if self.parts:
                    scores = self._replay_parts(n + raw)
                    stats["graph_replays"] += 1
                elif self.graph is not None:
                    self.graph.replay()
                    scores = self.scores
                    stats["graph_replays"] += 1
                else:
                    scores = self._step(n + raw)
                stats["steps"] += 1
            if inspect is not None:
                inspect(scores)
            chosen = self.token.view(-1).tolist()
            if not raw:
                on_first()
            for j, token in enumerate(chosen):
                if alive[j]:
                    results[j].append(token)
                    alive[j] = token not in b.eos
            if not any(alive):
                break
        return [b.answer(ids, out) for ids, out in zip(seqs, results, strict=True)]
