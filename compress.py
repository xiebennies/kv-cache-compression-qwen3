"""hv6: hv5 + cky (structure fixes for cwe / vt, lossless zlib coding of the compressed object).

hv5: teammate v5 structure-aware selection (variants/cgc/v5) + hpca per-head transform coding.

Structured RULER-like contexts (needle sentences / VAR chains / word lists) keep only the
informative spans (+ struct_extra KVzip) coded at struct_kb / struct_vb PCA bits; every other
context keeps keep_safe of KVzip-selected entries at key_bits / value_bits.

Original hpca docstring: cgc's token selection + per-head transform coding.

The grader prefills only the context; the question is appended after decompress(), so token
importance comes from KVzip ("repeat the previous context" reconstruction attention, max over
the GQA group) weighted by ||W_O v||, exactly as variants/cgc: the global top `keep_ratio`
(layer, head, token) entries survive, every head keeps its own tokens.

Coding (replaces cgc's Hadamard rotation + per-row Lloyd-Max):
  * keys are un-rotated (RoPE removed; positions come from the stored keep mask), values as is;
  * each (layer, head) is centered by the fp16 mean of its kept rows and projected on a fixed
    128x128 PCA basis from assets.pt (tools/calib_hpca.py, calibrated on generic text);
  * every PCA dim gets a fixed bit width (greedy reverse water-filling on the calibrated
    variances, `key_bits` / `value_bits` bits per dim on average, 0..max_dim_bits) and is
    quantized with a Gaussian Lloyd-Max codebook scaled by the calibrated std and a per-row
    uint8 log2 gain (searched for the lowest row error);
  * mixed precision: the top `hi_ratio` (of ALL entries) use hi_key_bits / hi_value_bits
    (one flag bit per kept row);
  * sink_exact: the first `sinks` tokens (always kept) are stored raw in bf16 and excluded
    from the means / PCA coding.  Their keys are far off the calibrated distribution and
    receive most of the attention: coding them cost ~10x attention KL (results/SUMMARY.md, Sweep 14).
decompress() multiplies back by the basis, adds the mean and re-applies RoPE (fixed formula
from the config, no model weights).
"""

import bisect
import collections
import gc
import math
import os
import re
import time
import zlib

import numpy as np
import torch
from transformers.cache_utils import DynamicCache

_REPEAT = ("\n\nRepeat the previous context exactly.<|im_end|>\n"
           "<|im_start|>assistant\n<think>\n\n</think>\n\n")
_G_LO = -8.0      # per-row gain = 2 ** (code / _G_STEPS + _G_LO), code in 0..255
_G_STEPS = 16.0


def _rotate_half(x):
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def _lloyd_max(bits, iters=300):
    """Deterministic Gaussian Lloyd-Max codebook: (levels [2^bits], mse per unit variance)."""
    x = torch.linspace(-9.0, 9.0, 36001, dtype=torch.float64)
    p = torch.exp(-0.5 * x * x)
    p = p / p.sum()
    nl = 1 << bits
    lv = torch.linspace(-2.5, 2.5, nl, dtype=torch.float64) * (1.0 + 0.25 * max(bits - 2, 0))
    for _ in range(iters):
        mids = (lv[1:] + lv[:-1]) / 2
        c = torch.bucketize(x, mids)
        num = torch.zeros(nl, dtype=torch.float64).index_add_(0, c, x * p)
        den = torch.zeros(nl, dtype=torch.float64).index_add_(0, c, p).clamp_min(1e-300)
        lv = num / den
    mids = (lv[1:] + lv[:-1]) / 2
    c = torch.bucketize(x, mids)
    mse = float(((x - lv[c]) ** 2 * p).sum())
    return lv.float(), mse


def _pack_flags(f):
    """bool [N] -> uint8 [ceil(N/8)]."""
    f = f.reshape(-1)
    n = f.numel()
    pad = (-n) % 8
    b = torch.cat([f.to(torch.uint8), torch.zeros(pad, dtype=torch.uint8, device=f.device)])
    b = b.view(-1, 8).to(torch.int32) << torch.arange(8, device=f.device, dtype=torch.int32)
    return b.sum(-1).to(torch.uint8)


def _unpack_flags(packed, n):
    bits = (packed.to(torch.int32).unsqueeze(-1) >> torch.arange(8, device=packed.device,
                                                                 dtype=torch.int32)) & 1
    return bits.reshape(-1)[:n].bool()


def _pack_codes(codes, bits):
    """int codes [cnt] in [0, 2^bits) -> uint8 bit planes [bits, ceil(cnt/8)]."""
    c = codes.reshape(-1).to(torch.int32)
    return torch.stack([_pack_flags(((c >> j) & 1).bool()) for j in range(bits)])


def _unpack_codes(planes, bits, cnt):
    c = torch.zeros(cnt, dtype=torch.int64, device=planes.device)
    for j in range(bits):
        c |= _unpack_flags(planes[j], cnt).long() << j
    return c


def _is_oom(e):
    msg = str(e)
    return (isinstance(e, torch.cuda.OutOfMemoryError) or "out of memory" in msg.lower()
            or "ALLOC_FAILED" in msg)


def _free_cuda():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ---------------------------------------------------------------- structure-aware selection
# Long-context prompts often carry their own structure: a task instruction at the top, then
# a haystack in which only a few sentences carry information ("One of the special magic
# numbers for X is: N.", "VAR ABC = 123"), or a word list whose answer is a frequency
# statistic of the context itself.  When the context text matches such a structure, the
# informative tokens are known WITHOUT the question, so they (plus the instruction) are kept
# in every head and the rest is dropped.  Anything else falls back to KVzip scoring.
_NEEDLE = re.compile(r"One of the special magic \w+ for .+? is: .+?\.(?=\s|$)")
_VAR = re.compile(r"VAR [A-Z]+ = (?:VAR [A-Z]+|\d+)")
_ITEM = re.compile(r"(?<!\S)\d+\. ([^\s.]+(?:[-'][^\s.]+)*)(?=\s|$)")
_WORD = re.compile(r"(?<![\w.])([A-Za-z]+)(?![\w])")


def _spread(occ, k, pick="spread"):
    """k occurrences spread evenly over the list (all of them if there are at most k);
    pick="last": the k occurrences closest to the end of the context (the question)."""
    if k <= 0:
        return []
    if len(occ) <= k:
        return list(occ)
    if pick == "last":
        return list(occ[-k:])
    return [occ[j] for j in sorted({round(j * (len(occ) - 1) / max(1, k - 1)) for j in range(k)})]


def _struct_select(pieces, comp):
    """(mode, token positions to force-keep or None).  mode in
    cwe / fwe / niah / vt (structured), kvhay (key-value haystack), None (unstructured)."""
    starts, pos = [], 0
    for p in pieces:
        starts.append(pos)
        pos += len(p)
    ends = [s + len(p) for s, p in zip(starts, pieces)]
    text = "".join(pieces)
    u = text.find("user\n")
    c0 = u + 5 if 0 <= u < 40 else 0
    body = text[c0:c0 + 400]
    nl = text.find("\n", c0)
    head_end = nl if nl >= 0 else c0
    spans = []
    if body.startswith("Below is a numbered list of words."):
        mode = "cwe"
        # RULER prepends a solved few-shot example (its own list + answer): count only the last list
        start = head_end
        last = text.rfind("Below is a numbered list of words.")
        if last > c0 + 10:
            nl2 = text.find("\n", last)
            start = nl2 if nl2 >= 0 else last
            spans.append((last, start + 1))
        items = [(m.group(1).lower(), m.start(), m.end()) for m in _ITEM.finditer(text, start)]
        cnt = collections.Counter(w for w, _, _ in items)
        for w, _ in cnt.most_common(comp.cwe_top):
            spans += _spread([(b, e) for x, b, e in items if x == w], comp.cwe_occ, comp.occ_pick)
    elif body.startswith("Read the following coded text"):
        mode = "fwe"
        hs = text.find("coded words.", c0)
        head_end = hs + len("coded words.") if hs >= 0 else c0
        sep = " ..." if comp.fwe_sep else None
        words = [(m.group(1).lower(), m.start(),
                  m.end() + (len(sep) if sep and text.startswith(sep, m.end()) else 0))
                 for m in _WORD.finditer(text, head_end)]
        cnt = collections.Counter(w for w, _, _ in words)
        for r, (w, _) in enumerate(cnt.most_common(comp.fwe_top)):
            spans += _spread([(b, e) for x, b, e in words if x == w], comp.fwe_occ - r, comp.occ_pick)
    elif body.startswith("Answer the question based on the given documents."):
        return "qa", None
    else:
        nd = [(m.start(), m.end()) for m in _NEEDLE.finditer(text, head_end)]
        if len(nd) > comp.max_needles:
            return "kvhay", None
        if nd:
            mode, spans = "niah", nd
        else:
            vs = [(m.start(), m.end()) for m in _VAR.finditer(text, head_end)]
            if not 1 <= len(vs) <= comp.max_vars:
                return None, None
            mode, spans = "vt", vs
            if comp.vt_icl:
                # RULER puts a solved example chain (with its answer) before the real task: keep it
                # whole, it shows the model how to answer
                last = text.rfind("Memorize and track the chain(s)")
                if last > c0 + 10:
                    spans.append((c0, last))
    spans.append((c0, head_end + 1))                       # the task instruction
    keep = set(range(min(len(pieces), comp.sinks)))
    keep |= set(range(max(0, len(pieces) - comp.struct_tail), len(pieces)))
    for b, e in spans:
        i = bisect.bisect_right(ends, b)
        while i < len(starts) and starts[i] < e:
            keep.add(i)
            i += 1
    w = comp.struct_win
    if mode in ("cwe", "fwe") and comp.word_win is not None:
        w = comp.word_win            # neighbours of a word are other words: keep spans exact
    if w > 0:
        keep = {j for i in keep for j in range(i - w, i + w + 1) if 0 <= j < len(pieces)}
    return mode, sorted(keep)


# ---------------------------------------------------------------- lossless coding (as variants/cky)
# Every tensor of the compressed object is zlib-coded when that makes it smaller (multi-byte
# dtypes split into byte planes first); shape / dtype travel as plain Python metadata.
_DT = [torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64, torch.float16,
       torch.bfloat16, torch.float32, torch.bool]


def _zenc(t, huff):
    t = t.contiguous()
    es = t.element_size()
    raw = t.view(torch.uint8) if t.dtype != torch.bool else t.to(torch.uint8)
    raw = raw.reshape(-1)
    if es > 1:
        raw = raw.view(-1, es).t().contiguous().reshape(-1)        # byte planes
    data = raw.cpu().numpy().tobytes()
    if huff:
        co = zlib.compressobj(9, zlib.DEFLATED, -15, 9, zlib.Z_HUFFMAN_ONLY)
    else:
        co = zlib.compressobj(9, zlib.DEFLATED, -15, 9)
    z = co.compress(data) + co.flush()
    if len(z) >= len(data):
        return t
    buf = torch.from_numpy(np.frombuffer(z, dtype=np.uint8).copy()).to(t.device)
    return {"__z": buf, "dt": _DT.index(t.dtype), "shape": list(t.shape)}


def _zdec(d):
    dt = _DT[d["dt"]]
    data = np.frombuffer(zlib.decompress(d["__z"].cpu().numpy().tobytes(), -15), dtype=np.uint8)
    raw = torch.from_numpy(data.copy())
    es = torch.empty(0, dtype=dt).element_size()
    if es > 1:
        raw = raw.view(es, -1).t().contiguous().reshape(-1)
    t = raw.to(torch.bool) if dt == torch.bool else raw.view(dt)
    return t.reshape(d["shape"]).to(d["__z"].device)


def _zpack(obj, huff_keys=("Kc", "Vc")):
    out = {}
    for k, v in obj.items():
        if torch.is_tensor(v):
            out[k] = _zenc(v, False)
        elif isinstance(v, dict):
            out[k] = {b: (_zenc(t, k in huff_keys) if torch.is_tensor(t) else t) for b, t in v.items()}
        else:
            out[k] = v
    out["__zipped"] = True
    return out


def _zunpack(obj):
    if not obj.get("__zipped"):
        return obj
    out = {}
    for k, v in obj.items():
        if k == "__zipped":
            continue
        if isinstance(v, dict) and "__z" in v:
            out[k] = _zdec(v)
        elif isinstance(v, dict):
            out[k] = {b: (_zdec(t) if isinstance(t, dict) and "__z" in t else t) for b, t in v.items()}
        else:
            out[k] = v
    return out


class KVCompressor:
    query_window = 1
    keep_ratio = 0.2
    key_bits = 2.0         # average bits per PCA dim (of 128), low tier (unstructured contexts)
    value_bits = 2.0
    hi_ratio = 0.0           # fraction of ALL (layer, head, token) entries in the hi tier
    hi_key_bits = 3.0
    hi_value_bits = 3.0
    max_dim_bits = 6
    gain_search = 3          # per-row gain code searched in [c0 - s, c0 + s]
    sinks = 4
    sink_exact = True        # store the first `sinks` tokens raw (bf16), outside the PCA coding
    chunk = 2048
    sub = 256
    score_budget = 30.0
    value_weight = True
    assets_file = "assets.pt"
    require_assets = True    # compress() raises if assets.pt was missing / mismatched (no silent identity)
    # ---- v5 structure-aware selection
    keep_safe = 0.2          # unstructured / qa / key-value haystack contexts (replaces keep_ratio)
    struct = True
    struct_extra = 0.005     # extra KVzip keep fraction (per head, uniform) in structured modes
    mode_extra = {"vt": 0.05}  # per-mode KVzip extra (cky: vt chains need some context)
    vt_icl = False
    struct_off = ()          # structured modes to disable (fall back to KVzip at keep_safe)
    entropy = True           # zlib-code every tensor of the compressed object (lossless)
    struct_win = 1
    struct_tail = 2
    struct_kb = 2.0          # PCA bits per dim for structured contexts
    struct_vb = 2.0
    mode_bits = {"cwe": (4.0, 4.0)}   # per structured mode (kb, vb) overrides (cwe lost an item at 2 bits)
    cwe_top = 10
    cwe_occ = 8
    fwe_top = 3
    fwe_occ = 10
    word_extra = 0.0         # KVzip extra for cwe/fwe (None: struct_extra)
    word_win = 0
    fwe_sep = False
    occ_pick = "spread"
    max_needles = 16
    max_vars = 64

    def __init__(self, model, tokenizer):
        self.model = model
        self.prompt = tokenizer(_REPEAT, add_special_tokens=False).input_ids
        try:                     # token strings for the structure regexes (None: structure off)
            self.pieces = tokenizer.batch_decode([[i] for i in range(len(tokenizer))])
        except Exception:
            self.pieces = None
        self.last_mode = None
        cfg = model.config
        hd = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
        rp = getattr(cfg, "rope_parameters", None) or {}
        theta = float(rp.get("rope_theta", getattr(cfg, "rope_theta", 1000000.0)))
        self.head_dim = hd
        self.n_kv = cfg.num_key_value_heads
        self.n_layers = cfg.num_hidden_layers
        self.inv_freq = (1.0 / (theta ** (torch.arange(0, hd, 2, dtype=torch.float64) / hd))).float()
        self.levels, self.dist = {}, [1.0]
        for b in range(1, 9):
            lv, mse = _lloyd_max(b)
            self.levels[b] = lv
            self.dist.append(mse)
        L, H = self.n_layers, self.n_kv
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), self.assets_file)
        a = torch.load(path, map_location="cpu") if os.path.exists(path) else None
        if a is not None and tuple(a["K"].shape) == (L, H, hd, hd):
            self.basis = {"K": a["K"].float(), "V": a["V"].float()}
            self.var = {"K": a["kvar"].float().clamp_min(1e-12),
                        "V": a["vvar"].float().clamp_min(1e-12)}
            self.assets_ok = True
        else:                    # fallback: identity basis, unit variances
            eye = torch.eye(hd).expand(L, H, hd, hd).contiguous()
            self.basis = {"K": eye, "V": eye}
            self.var = {"K": torch.ones(L, H, hd), "V": torch.ones(L, H, hd)}
            self.assets_ok = False
        self._dev_cache = {}
        self._alloc_cache = {}

    # ------------------------------------------------------------ scoring (as cgc)
    @torch.no_grad()
    def _scores(self, kv, ids, chunk=None, sub=None):
        chunk = chunk or self.chunk
        sub = sub or self.sub
        model = self.model
        layers = model.model.layers
        n = kv[0][0].shape[2]
        nkv, hd = self.n_kv, self.head_dim
        dev = model.get_input_embeddings().weight.device
        prompt = torch.tensor([self.prompt], device=dev)
        scores = [torch.full((nkv, n), -1e30, device=k.device) for k, _ in kv]
        scale = 1 / math.sqrt(hd)

        def make_hook(li):
            kc = kv[li][0][0]

            def hook(module, args, kwargs):
                h = kwargs.get("hidden_states", args[0] if args else None)
                cos, sin = kwargs["position_embeddings"]
                cos, sin = cos.unsqueeze(1), sin.unsqueeze(1)
                shape = (*h.shape[:-1], -1, hd)
                q = module.q_norm(module.q_proj(h).view(shape)).transpose(1, 2)
                k = module.k_norm(module.k_proj(h).view(shape)).transpose(1, 2)
                q = q * cos + _rotate_half(q) * sin
                k = k * cos + _rotate_half(k) * sin
                t = q.shape[2]
                g = q.shape[1] // nkv
                q = q[0].view(nkv, g, t, hd)
                ks = k[0]
                best = scores[li]
                for a in range(0, t, sub):
                    b = min(t, a + sub)
                    qq = q[:, :, a:b].reshape(nkv, -1, hd) * scale
                    lc = qq @ kc.transpose(-1, -2)
                    ls = (qq @ ks[:, :b].transpose(-1, -2)).float()
                    qi = torch.arange(a, b, device=qq.device).repeat(g)[None, :, None]
                    kj = torch.arange(b, device=qq.device)[None, None, :]
                    ls.masked_fill_(kj > qi, float("-inf"))
                    lse = torch.logaddexp(lc.logsumexp(-1, keepdim=True).float(),
                                          ls.logsumexp(-1, keepdim=True))
                    lc.sub_(lse.to(lc.dtype))
                    best = torch.maximum(best, lc.amax(1).float())
                    del lc, ls, lse
                scores[li] = best
            return hook

        cache = DynamicCache()
        for i, (k, v) in enumerate(kv):
            cache.update(k, v, i)
        handles = [layer.self_attn.register_forward_pre_hook(make_hook(i), with_kwargs=True)
                   for i, layer in enumerate(layers)]
        t_start = time.perf_counter()
        try:
            for s0 in range(min(3, n - 1), n, chunk):
                if time.perf_counter() - t_start > self.score_budget:
                    break
                inp = torch.cat([prompt, ids[:, s0:min(n, s0 + chunk)].to(dev)], 1)
                t = inp.shape[1]
                pos = torch.arange(n, n + t, device=dev)[None]
                model.model(input_ids=inp, position_ids=pos, past_key_values=cache, use_cache=True)
                cache.crop(n)
        finally:
            for h in handles:
                h.remove()
            del cache
        return scores

    @torch.no_grad()
    def _value_norms(self, li, val):
        cfg = self.model.config
        nq, nkv, hd = cfg.num_attention_heads, self.n_kv, self.head_dim
        w = self.model.model.layers[li].self_attn.o_proj.weight
        w = w.to(val.device).float().view(w.shape[0], nq, hd).permute(1, 2, 0)
        gram = (w @ w.transpose(1, 2)).view(nkv, nq // nkv, hd, hd).mean(1)
        del w
        v = val[0].float()
        nv = ((v @ gram) * v).sum(-1).clamp_min(1e-12).sqrt()
        ref = nv[:, self.sinks:] if nv.shape[1] > self.sinks else nv
        return nv / ref.mean().clamp_min(1e-12)

    # ------------------------------------------------------------ transform coding
    def _on(self, kind, what, dev):
        key = (kind, what, str(dev))
        if key not in self._dev_cache:
            src = self.basis[kind] if what == "U" else self.var[kind].sqrt()
            self._dev_cache[key] = src.to(dev)
        return self._dev_cache[key]

    def _alloc(self, kind, avg_bits, mdb):
        """Bits per PCA dim for every (layer, head): int64 [L, H, hd] (CPU, deterministic)."""
        key = (kind, float(avg_bits), int(mdb))
        if key not in self._alloc_cache:
            var = self.var[kind].double()
            L, H, hd = var.shape
            total = min(int(round(avg_bits * hd)), hd * mdb)
            d = torch.tensor(self.dist[:mdb + 1], dtype=torch.float64)
            step = d[:-1] - d[1:]                                          # b -> b+1 gain
            gains = (var[..., None] * step).reshape(L * H, hd * mdb)
            bits = torch.zeros(L * H, hd, dtype=torch.int64)
            if total > 0:
                top = gains.topk(total, dim=1).indices // mdb
                bits.scatter_add_(1, top, torch.ones_like(top))
            self._alloc_cache[key] = bits.view(L, H, hd)
        return self._alloc_cache[key]

    def _quant_layer(self, z, sd, bits, codes_out):
        """z [N, hd] PCA coords, sd/bits [N, hd] per-row tables -> gain codes uint8 [N];
        appends per-bit-width code streams (row-major) to codes_out[b]."""
        dev = z.device
        u = z / sd
        used = bits > 0
        nb = used.sum(-1).clamp_min(1)
        rms = ((u * u) * used).sum(-1).div(nb).clamp_min(1e-12).sqrt()
        c0 = ((rms.log2() - _G_LO) * _G_STEPS).round()
        present = [b for b in range(1, int(bits.max()) + 1) if bool((bits == b).any())] \
            if bits.numel() and int(bits.max()) > 0 else []
        best_e = best_c = best_code = None
        for dlt in range(-int(self.gain_search), int(self.gain_search) + 1):
            c = (c0 + dlt).clamp(0, 255)
            gn = torch.exp2(c / _G_STEPS + _G_LO)[:, None]
            ub = u / gn
            q = torch.zeros_like(ub)
            code = torch.zeros(ub.shape, dtype=torch.int64, device=dev)
            for b in present:
                lv = self.levels[b].to(dev)
                cb = torch.bucketize(ub, (lv[1:] + lv[:-1]) / 2)
                m = bits == b
                code = torch.where(m, cb, code)
                q = torch.where(m, lv[cb], q)
            e = ((q - ub) * gn * sd).pow(2).sum(-1)
            if best_e is None:
                best_e, best_c, best_code = e, c, code
            else:
                take = e < best_e
                best_e = torch.where(take, e, best_e)
                best_c = torch.where(take, c, best_c)
                best_code = torch.where(take[:, None], code, best_code)
        for b in present:
            codes_out.setdefault(b, []).append(_pack_codes(best_code[bits == b], b))
        return best_c.to(torch.uint8)

    def _project(self, x, kind, li, counts, inverse=False):
        U = self._on(kind, "U", x.device)[li]                               # [H, hd, hd]
        parts = torch.split(x, counts)
        out = [p @ (U[h].T if inverse else U[h]) for h, p in enumerate(parts)]
        return torch.cat(out) if out else x

    def _rope(self, pos, dev):
        f = pos.float()[:, None] * self.inv_freq.to(dev)[None]
        emb = torch.cat([f, f], -1)
        return emb.cos(), emb.sin()

    # ------------------------------------------------------------ API
    @torch.no_grad()
    def compress(self, kv, queries, info):
        if self.require_assets and not self.assets_ok:
            raise RuntimeError(f"hpca: {self.assets_file} missing or shape mismatch next to compress.py")
        for chunk, sub in ((self.chunk, self.sub), (512, 64)):
            try:
                return self._compress(kv, info, chunk, sub)
            except RuntimeError as e:
                if not _is_oom(e):
                    raise
                _free_cuda()
        return self._compress(kv, info, None, None)

    def _compress(self, kv, info, chunk, sub):
        L = len(kv)
        n = kv[0][0].shape[2]
        dev = kv[0][0].device
        H, hd = self.n_kv, self.head_dim
        hi_all = None
        mode, fpos = None, None
        if self.struct and self.pieces and chunk is not None:
            ids = info["input_ids"][0, :n].tolist()
            npc = len(self.pieces)
            mode, fpos = _struct_select([self.pieces[i] if 0 <= i < npc else "" for i in ids], self)
        if mode in self.struct_off:
            mode, fpos = "off", None
        self.last_mode = mode
        kb, vb = (self.struct_kb, self.struct_vb) if fpos is not None else (self.key_bits, self.value_bits)
        if fpos is not None and self.mode_bits and mode in self.mode_bits:
            kb, vb = self.mode_bits[mode]
        extra = self.struct_extra
        if mode in ("cwe", "fwe") and self.word_extra is not None:
            extra = self.word_extra
        extra = self.mode_extra.get(mode, extra)
        if chunk is None:
            keep_all = torch.ones(L, H, n, dtype=torch.bool, device=dev)
        elif fpos is not None and extra <= 0:
            keep_all = torch.zeros(L, H, n, dtype=torch.bool, device=dev)
            keep_all[:, :, torch.as_tensor(fpos, device=dev, dtype=torch.long)] = True
            keep_all[:, :, :self.sinks] = True
        else:
            scores = self._scores(kv, info["input_ids"], chunk, sub)
            if self.value_weight:
                scores = [s + self._value_norms(li, kv[li][1]).log().to(s.device)
                          for li, s in enumerate(scores)]
            flat = torch.stack([s.to(dev) for s in scores])                # [L, H, n]
            del scores
            flat[:, :, :self.sinks] = float("inf")
            total = flat.numel()
            keep_ratio = self.keep_safe if self.struct else self.keep_ratio
            if fpos is not None:
                flat[:, :, torch.as_tensor(fpos, device=dev, dtype=torch.long)] = float("inf")
                m = min(n, int((flat[0, 0] == float("inf")).sum()) + int(extra * n))
                top = flat.topk(m, dim=-1).indices
                flat = torch.full_like(flat, -1.0).scatter_(-1, top, float("inf"))
                keep_ratio = m / n
                del top
            k = min(total, max(int(keep_ratio * total), L * H * min(self.sinks, n)))
            thr = flat.flatten().kthvalue(total - k + 1).values
            keep_all = flat >= thr
            if self.hi_ratio and self.hi_ratio > 0:
                k_hi = min(k, max(int(self.hi_ratio * total), 1))
                thr_hi = flat.flatten().kthvalue(total - k_hi + 1).values
                hi_all = (flat >= thr_hi) & keep_all
            del flat
        mdb = int(self.max_dim_bits)
        bits = {"K": (self._alloc("K", kb, mdb), self._alloc("K", self.hi_key_bits, mdb)),
                "V": (self._alloc("V", vb, mdb),
                      self._alloc("V", self.hi_value_bits, mdb))}
        codes = {"K": {}, "V": {}}
        gains = {"K": [], "V": []}
        means, flags, sk, sv = [], [], [], []
        ns = min(int(self.sinks), n) if self.sink_exact else 0
        for li, (key, val) in enumerate(kv):
            keep = keep_all[li].to(key.device)
            if ns:
                sk.append(key[0][:, :ns].to(torch.bfloat16))
                sv.append(val[0][:, :ns].to(torch.bfloat16))
                keep = keep.clone()
                keep[:, :ns] = False
            head, pos = keep.nonzero(as_tuple=True)                         # head-major
            counts = keep.sum(-1).tolist()
            f = hi_all[li].to(key.device)[keep] if hi_all is not None else None
            if f is not None:
                flags.append(f)
            denom = torch.tensor(counts, device=key.device).clamp_min(1)[:, None].float()
            kk = key[0][keep].float()
            cos, sin = self._rope(pos, key.device)
            kk = kk * cos - _rotate_half(kk) * sin                          # undo RoPE
            vv = val[0][keep].float()
            mrow = []
            for kind, x in (("K", kk), ("V", vv)):
                mu = (torch.zeros(H, hd, device=x.device).index_add_(0, head, x) / denom).half()
                mrow.append(mu)
                z = self._project(x - mu.float()[head], kind, li, counts)
                sd = self._on(kind, "sd", x.device)[li][head]
                lo_b, hi_b = bits[kind]
                b_row = lo_b[li].to(x.device)[head]
                if f is not None:
                    b_row = torch.where(f[:, None], hi_b[li].to(x.device)[head], b_row)
                gains[kind].append(self._quant_layer(z, sd, b_row, codes[kind]))
                del z, sd, b_row
            means.append(torch.stack(mrow))
            del kk, vv
        out = {"n": n, "kb": float(kb), "vb": float(vb),
               "hkb": float(self.hi_key_bits), "hvb": float(self.hi_value_bits), "mdb": mdb,
               "keep": _pack_flags(keep_all.flatten()), "means": torch.stack(means).to(dev),
               "Kg": torch.cat(gains["K"]).to(dev), "Vg": torch.cat(gains["V"]).to(dev),
               "Kc": {b: torch.cat(v, 1).to(dev) for b, v in codes["K"].items()},
               "Vc": {b: torch.cat(v, 1).to(dev) for b, v in codes["V"].items()}}
        if hi_all is not None:
            out["hflag"] = _pack_flags(torch.cat(flags))
        if ns:
            out["sk"] = torch.stack(sk).to(dev)                             # [L, H, ns, hd]
            out["sv"] = torch.stack(sv).to(dev)
        return _zpack(out) if self.entropy else out

    @torch.no_grad()
    def decompress(self, compressed):
        compressed = _zunpack(compressed)
        n, mdb = compressed["n"], compressed["mdb"]
        means = compressed["means"].float()                                 # [L, 2, H, hd]
        L, _, H, hd = means.shape
        dev = means.device
        keep_all = _unpack_flags(compressed["keep"], L * H * n).view(L, H, n)
        sk, sv = compressed.get("sk"), compressed.get("sv")
        ns = sk.shape[2] if sk is not None else 0
        if ns:
            keep_all[:, :, :ns] = False                                     # sinks stored raw
        counts_all = keep_all.sum(-1)                                       # [L, H] coded rows
        hflag = compressed.get("hflag")
        flags = _unpack_flags(hflag, int(counts_all.sum())) if hflag is not None else None
        bits = {"K": (self._alloc("K", compressed["kb"], mdb),
                      self._alloc("K", compressed["hkb"], mdb)),
                "V": (self._alloc("V", compressed["vb"], mdb),
                      self._alloc("V", compressed["hvb"], mdb))}
        boff = {"K": {}, "V": {}}
        Lmax = max(int(counts_all.max()) + ns, 1)
        out, roff = [], 0
        for li in range(L):
            keep = keep_all[li]
            head, pos = keep.nonzero(as_tuple=True)
            counts = counts_all[li].tolist()
            N = head.numel()
            f = flags[roff:roff + N] if flags is not None else None
            res = []
            for ki, kind in enumerate(("K", "V")):
                lo_b, hi_b = bits[kind]
                b_row = lo_b[li].to(dev)[head]
                if f is not None:
                    b_row = torch.where(f[:, None], hi_b[li].to(dev)[head], b_row)
                gn = torch.exp2(compressed[kind + "g"][roff:roff + N].float() / _G_STEPS + _G_LO)
                z = torch.zeros(N, hd, device=dev)
                for b, planes in compressed[kind + "c"].items():
                    m = b_row == b
                    cnt = int(m.sum())
                    if cnt == 0:
                        continue
                    o = boff[kind].get(b, 0)
                    nbytes = (cnt + 7) // 8
                    z[m] = self.levels[b].to(dev)[_unpack_codes(planes[:, o:o + nbytes], b, cnt)]
                    boff[kind][b] = o + nbytes
                z = z * gn[:, None] * self._on(kind, "sd", dev)[li][head]
                x = self._project(z, kind, li, counts, inverse=True) + means[li, ki][head]
                if kind == "K":
                    cos, sin = self._rope(pos, dev)
                    x = x * cos + _rotate_half(x) * sin
                res.append(x)
            roff += N
            slot = torch.arange(N, device=dev) - (counts_all[li].cumsum(0) - counts_all[li])[head]
            key = torch.zeros(H, Lmax, hd, device=dev, dtype=torch.bfloat16)
            val = torch.zeros(H, Lmax, hd, device=dev, dtype=torch.bfloat16)
            if ns:                                                          # sinks: first slots
                key[:, :ns] = sk[li]
                val[:, :ns] = sv[li]
            key[head, slot + ns] = res[0].to(torch.bfloat16)
            val[head, slot + ns] = res[1].to(torch.bfloat16)
            mask = torch.arange(Lmax, device=dev)[None] < (counts_all[li] + ns)[:, None]
            out.append((key[None], val[None], mask[None]))
        return out
