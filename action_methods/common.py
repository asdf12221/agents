"""Shared primitives for mechanism-driven source-control interventions."""

from contextlib import ExitStack, contextmanager
import math
import torch

from action_control.intervene import finish, position, prompt, rotated
from binding_screen import prefix
from discovery_carry import kv
from pollution_intervene import hook
from retention.plan import windows


def js_divergence(logp_a: torch.Tensor, logp_b: torch.Tensor) -> torch.Tensor:
    """Jensen-Shannon divergence between two full-vocabulary log-probability vectors."""
    a = logp_a.float()
    b = logp_b.float()
    mid = torch.logaddexp(a, b) - math.log(2.0)
    val = 0.5 * ((a.exp() * (a - mid)).sum() + (b.exp() * (b - mid)).sum())
    return val.clamp_min(0.0)


def neutral_selector_id(tok, selector_ids=()):
    """Pick a neutral single-token replacement distinct from the competing selectors."""
    candidates = ("?", "_", "-", "X", "N", "0")
    for text in candidates:
        ids = tok.encode(text, add_special_tokens=False)
        if len(ids) == 1 and ids[0] not in selector_ids:
            return ids[0]
    vocab_size = getattr(tok, "vocab_size", 1000)
    for tid in range(min(vocab_size, 256)):
        if tid not in selector_ids:
            return tid
    return 0


def make_neutral_tail(tok, tail, rival_tail=None):
    """Replace the single selector token at tail[0] with a neutral placeholder token."""
    avoid = {tail[0]}
    if rival_tail:
        avoid.add(rival_tail[0])
    nid = neutral_selector_id(tok, avoid)
    return [nid] + list(tail[1:])


def suffix_layers(num_layers: int):
    """Middle-early layer span [floor(N/3), floor(N/2)) from F12/phase protocol."""
    return range(num_layers // 3, max(num_layers // 3 + 1, num_layers // 2))


def late_layers(ctx) -> list:
    """Late amplification layers from pivot+1 to N-1 (F10/F11)."""
    loc = windows(ctx.p, len(ctx.blocks))
    return list(loc["all"])


def capture_decision_trace(ctx, tail, pre, layers=None):
    """Capture late Attn/MLP deltas, pivot state, final pre-norm residual, and logits."""
    if layers is None:
        layers = late_layers(ctx)
    pos = position(ctx, tail, pre)
    attn_out, mlp_out, states = {}, {}, {}
    with ExitStack() as stack:
        def _final(mod, args):
            states["final"] = args[0][0, -1].detach().float().clone()

        stack.callback(ctx.model.model.norm.register_forward_pre_hook(_final).remove)

        def _pivot(mod, args, out):
            h = out[0] if isinstance(out, tuple) else out
            states["pivot"] = h[0, -1].detach().float().clone()

        stack.enter_context(hook(ctx.blocks[ctx.p], _pivot))

        for j in layers:
            block = ctx.blocks[j]

            def _attn(mod, args, out, j=j):
                attn_out[j] = out[0][0, -1].detach().float().clone()

            def _mlp(mod, args, out, j=j):
                mlp_out[j] = out[0, -1].detach().float().clone()

            stack.enter_context(hook(block.self_attn, _attn))
            stack.enter_context(hook(block.mlp, _mlp))

        logits = ctx.forward([pre[-1]], pos).logits[0, -1].detach().float().clone()
    return dict(
        pos=pos,
        attn=attn_out,
        mlp=mlp_out,
        pivot=states["pivot"],
        final=states["final"],
        logits=logits,
    )


def antagonism_stats(attn_map: dict, mlp_map: dict) -> dict:
    """Compute layerwise cosine similarity between Attn and MLP residual writes (F10)."""
    cosines = []
    ratios = []
    for j in sorted(attn_map):
        if j not in mlp_map:
            continue
        a = attn_map[j].float().flatten()
        m = mlp_map[j].float().flatten()
        na = a.norm().clamp_min(1e-8)
        nm = m.norm().clamp_min(1e-8)
        cosines.append(float((a @ m) / (na * nm)))
        ratios.append(float(nm / na))
    if not cosines:
        return dict(cos_mean=0.0, cos_min=0.0, neg_frac=0.0, ratio_mean=1.0, layer_cos=[])
    return dict(
        cos_mean=sum(cosines) / len(cosines),
        cos_min=min(cosines),
        neg_frac=sum(c < 0.0 for c in cosines) / len(cosines),
        ratio_mean=sum(ratios) / len(ratios),
        layer_cos=cosines,
    )


def probe_neutral_prior(ctx, tail, rival_tail=None, pre=None):
    """Run one short suffix pass with neutral selector q_null reusing history KV H."""
    n_tail = make_neutral_tail(ctx.tok, tail, rival_tail)
    use_pre = list(pre) if pre else list(prefix(ctx.tok, "code", False))
    trace = capture_decision_trace(ctx, n_tail, use_pre)
    trace["neutral_tail"] = n_tail
    trace["logp"] = trace["logits"].log_softmax(-1)
    return trace


@contextmanager
def inject_final_residual(ctx, delta: torch.Tensor):
    """Add a residual correction right before the final RMSNorm/LayerNorm."""
    if delta is None or float(delta.norm()) == 0.0:
        yield
        return

    def _hook(mod, args):
        x = args[0]
        d = delta.to(device=x.device, dtype=torch.float32)
        edited = x.float().clone()
        edited[:, -1, :] = edited[:, -1, :] + d.reshape(1, -1)
        return (edited.to(x.dtype),) + args[1:]

    handle = ctx.model.model.norm.register_forward_pre_hook(_hook)
    try:
        yield
    finally:
        handle.remove()


def build_parallel_position_ids(seq_len: int, early_span: list, late_span: list):
    """Assign identical RoPE start coordinates to parallel early and late tool records.

    Tokens inside `late_span` reuse the position coordinates starting at `min(early_span)`,
    removing the linear order offset between semantically parallel tool receipts.
    Tokens after `late_span` continue monotonically after `max(early_end, late_virtual_end)`.
    """
    pos = list(range(seq_len))
    if not early_span or not late_span:
        return pos
    e_start = min(early_span)
    l_start = min(late_span)
    l_end = max(late_span)
    if l_start <= max(early_span):
        return pos
    # Map late_span tokens to start at e_start with their internal offsets preserved.
    for idx in late_span:
        pos[idx] = e_start + (idx - l_start)
    # Keep post-late tokens monotonically increasing beyond the original pre-late span.
    # Anything between early_span and late_span stays intact; tokens after late_span
    # keep their original positions >= l_start so no query token collides with history.
    for idx in range(l_end + 1, seq_len):
        pos[idx] = idx
    return pos


def build_block_diagonal_mask(
    seq_len: int,
    early_span: list,
    late_span: list,
    device=None,
    dtype=torch.float32,
):
    """Build a 4D additive causal mask that blocks late_span from attending to early_span."""
    neg_inf = torch.finfo(dtype).min
    mask = torch.full((1, 1, seq_len, seq_len), neg_inf, device=device, dtype=dtype)
    mask = torch.triu(mask, diagonal=1)
    if early_span and late_span:
        e_idx = torch.tensor(early_span, device=device, dtype=torch.long)
        l_idx = torch.tensor(late_span, device=device, dtype=torch.long)
        mask[:, :, l_idx[:, None], e_idx[None, :]] = neg_inf
    return mask
