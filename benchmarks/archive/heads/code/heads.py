"""H3 head-adaptive dense / light / moderate / strong attention for one verified layout."""

import mlx.core as mx

from tiles import length, masked, nk, nq

levels = (0.0, 1.0e-6, 1.0e-5, 6.0e-5)


def plan(q, k, v, limit=0.005):
    h = q.shape[1]
    assert (
        q.shape == k.shape == v.shape == (1, h, 13641, 128) and q.dtype == mx.bfloat16
    )
    # 459 text + 336 first-frame + 414 audio. Round the union up to 1216.
    qa = q[0, :, :-9].reshape(h, nq - 1, 64, 128).mean(axis=2).astype(mx.float32)
    ka = k[0, :, :-9].reshape(h, nk - 1, 16, 128).mean(axis=2).astype(mx.float32)
    p = mx.softmax((qa @ ka.swapaxes(-1, -2)) * (128**-0.5), axis=-1, precise=True)
    # Probe rows span all four temporal quarters. Never probe the protected prefix.
    ix = mx.array(
        [1216 + int((i + 0.5) * (13632 - 1216) / 16) for i in range(16)], dtype=mx.int32
    )
    grouped = mx.take(p, ix // 64, axis=1)
    grouped = mx.where(mx.arange(nk - 1) < 76, 1.0, grouped)
    full = mx.take(q[0], ix, axis=1)
    logits = (full @ k[0].swapaxes(1, 2)).astype(mx.float32) * (128**-0.5)
    weights = mx.softmax(logits, axis=-1, precise=True)
    vals = v[0].astype(mx.float32)
    ref = weights @ vals
    norm = mx.sum(ref * ref, axis=-1)
    chosen = mx.zeros((h,), mx.int32)
    tested = []
    for i, threshold in enumerate(levels[1:], 1):
        lost = mx.where(
            (grouped < threshold)[:, :, :, None],
            weights[:, :, :-9].reshape(h, 16, nk - 1, 16),
            0.0,
        ).reshape(h, 16, length - 9)
        loss = mx.sum(lost, axis=2, keepdims=True)
        diff = (lost @ vals[:, :-9, :] - loss * ref) / mx.maximum(1.0 - loss, 1e-12)
        err = mx.sum(mx.square(diff), axis=2)
        ratio = mx.sum(err, axis=1) / mx.maximum(mx.sum(norm, axis=1), 1e-20)
        worst = mx.max(err / mx.maximum(norm, 1e-20), axis=1)
        ok = (
            (ratio <= limit**2)
            & (worst <= (3 * limit) ** 2)
            & (mx.max(loss, axis=(1, 2)) < 0.04)
        )
        chosen = mx.where(ok, i, chosen)
        tested.append(mx.sqrt(ratio))
    cut = mx.take(mx.array(levels, dtype=mx.float32), chosen)
    keep = (mx.arange(nq - 1)[:, None] < 19) | (mx.arange(nk - 1)[None, :] < 76)
    mask = mx.pad(
        ((p >= cut[:, None, None]) | keep).astype(mx.uint8),
        [(0, 0), (0, 1), (0, 1)],
        constant_values=1,
    )
    return mask, chosen, mx.stack(tested, axis=1)


def dispatch(q, k, v, mask):
    h = q.shape[1]
    return masked(
        inputs=[q, k, v, mask],
        template=[("BQ", 64), ("BK", 16), ("L", length), ("H", h)],
        grid=(nq * 256, h, 1),
        threadgroup=(256, 1, 1),
        output_shapes=[(1, length, h, 128)],
        output_dtypes=[mx.bfloat16],
    )[0]


def run(q, k, v, limit=0.005):
    mask, chosen, tests = plan(q, k, v, limit)
    return dispatch(q, k, v, mask), chosen, tests, mask
