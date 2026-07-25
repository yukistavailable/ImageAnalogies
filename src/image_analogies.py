from dataclasses import dataclass

import numpy as np
from skimage.color import rgb2yiq, yiq2rgb
from skimage.transform import pyramid_gaussian, resize
from sklearn.neighbors import NearestNeighbors

try:
    import faiss

    _HAS_FAISS = True
except ImportError:
    _HAS_FAISS = False


def build_gaussian_pyramid(image: np.ndarray, levels: int) -> list[np.ndarray]:
    pyr = list(
        pyramid_gaussian(image, max_layer=levels - 1, downscale=2, channel_axis=-1)
    )
    pyr = pyr[::-1]
    return [np.atleast_3d(p).astype(np.float32) for p in pyr]


def build_laplacian_pyramid(pyr: list[np.ndarray]) -> list[np.ndarray]:
    lap = [np.zeros_like(pyr[0])]
    for l in range(1, len(pyr)):
        h, w, c = pyr[l].shape
        up = resize(pyr[l - 1], (h, w, c), order=1, anti_aliasing=False).astype(
            np.float32
        )
        lap.append(pyr[l] - up)
    return lap


def luminance_remap(
    A_lum: np.ndarray, Ap_lum: np.ndarray, B_lum: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    muA, sigmaA = A_lum.mean(), A_lum.std()
    muB, sigmaB = B_lum.mean(), B_lum.std()
    scale = sigmaB / sigmaA
    return (A_lum - muA) * scale + muB, (Ap_lum - muA) * scale + muB


def extract_neighborhoods(
    image: np.ndarray, size: int, casual: bool = False, pad_mode: str = "reflect"
) -> np.ndarray:
    H, W, C = image.shape
    pad = size // 2
    padded = np.pad(image, ((pad, pad), (pad, pad), (0, 0)), mode=pad_mode)
    s = padded.strides
    patches = (
        np.lib.stride_tricks.as_strided(
            padded,
            shape=(H, W, size, size, C),
            strides=(s[0], s[1], s[0], s[1], s[2]),
        )
        .reshape(H, W, size * size * C)
        .copy()
        .astype(np.float32)
    )

    if casual:
        center = size * size // 2
        mask = np.ones(size * size, dtype=np.float32)
        mask[center:] = 0.0
        patches *= np.repeat(mask, C)[None, None, :]

    return patches


def build_feature_vectors(
    fine_unfiltered: np.ndarray,
    fine_filtered: np.ndarray,
    coarse_unfiltered: np.ndarray,
    coarse_filtered: np.ndarray,
    fine_size: int = 5,
    coarse_size: int = 3,
    casual_filtered: bool = False,
    fine_lap: np.ndarray | None = None,
    lap_weight: float = 0.0,
):
    def w(size, C):
        return 1.0 / np.sqrt(size * size * C)

    C = fine_unfiltered.shape[-1]
    parts = [extract_neighborhoods(fine_unfiltered, fine_size) * w(fine_size, C)]

    if fine_filtered is not None:
        parts.append(
            extract_neighborhoods(fine_filtered, fine_size, casual=casual_filtered)
            * w(fine_size, C)
        )

    if coarse_unfiltered is not None:
        H, W = fine_filtered.shape[:2]
        cu = extract_neighborhoods(coarse_unfiltered, coarse_size) * w(coarse_size, C)
        parts.append(_upsample_index(cu, H, W))
        if coarse_filtered is not None:
            cf = extract_neighborhoods(coarse_filtered, coarse_size) * w(coarse_size, C)
            parts.append(_upsample_index(cf, H, W))

    if fine_lap is not None:
        parts.append(
            extract_neighborhoods(fine_lap, fine_size) * w(fine_size, C) * lap_weight
        )

    feat = np.concatenate(parts, axis=-1)
    return feat.reshape(-1, feat.shape[-1])


def _upsample_index(coarse_patches: np.ndarray, H: int, W: int) -> np.ndarray:
    ch, cw = coarse_patches.shape[:2]
    ys = (np.arange(H) * ch // H).clip(0, ch - 1)
    xs = (np.arange(W) * cw // W).clip(0, cw - 1)
    return coarse_patches[ys][:, xs]


def _build_ann(src_feat: np.ndarray):
    """Build FAISS (preferred) or sklearn ANN index."""
    src_feat = np.ascontiguousarray(src_feat, dtype=np.float32)
    if _HAS_FAISS:
        idx = faiss.IndexFlatL2(src_feat.shape[1])
        idx.add(src_feat)
        return ("faiss", idx)
    return (
        "sklearn",
        NearestNeighbors(n_neighbors=1, algorithm="kd_tree").fit(src_feat),
    )


def _query_ann(index_info, query: np.ndarray):
    """Returns (distance_L2, flat_index) for a single query vector."""
    kind, idx = index_info
    q = np.ascontiguousarray(query[None, :], dtype=np.float32)
    if kind == "faiss":
        d2, i = idx.search(q, 1)
        return float(np.sqrt(d2[0, 0])), int(i[0, 0])  # L2 distance
    d, i = idx.kneighbors(q, return_distance=True)
    return float(d[0, 0]), int(i[0, 0])


def _causal_offsets(size: int):
    """(dy, dx) offsets for the causal (upper) half of the patch."""
    pad = size // 2
    center = size * size // 2
    offsets = []
    for dy in range(-pad, pad + 1):
        for dx in range(-pad, pad + 1):
            lin = (dy + pad) * size + (dx + pad)
            if lin >= center:
                return offsets
            offsets.append((dy, dx))
    return offsets


_COH_OFFSETS = []
for _dy in range(-2, 1):
    for _dx in range(-2, 3):
        if _dy == 0 and _dx >= 0:
            continue
        _COH_OFFSETS.append((_dy, _dx))


@dataclass
class ImageAnalogyConfig:
    levels: int = 4
    fine_size: int = 5
    coarse_size: int = 3
    kappa: float = 5.0
    use_luminance: bool = True
    remap_luminance: bool = True
    use_laplacian: bool = False
    lap_weight: float = (
        1.0  # relative weight of the Laplacian term after per-level std normalization
    )


class ImageAnalogies:
    def __init__(self, config: ImageAnalogyConfig | None = None):
        self.cfg = config or ImageAnalogyConfig()

    def _to_working(self, A, Ap, B):
        if self.cfg.use_luminance:
            A_yiq, Ap_yiq, B_yiq = rgb2yiq(A), rgb2yiq(Ap), rgb2yiq(B)
            A_l, Ap_l, B_l = A_yiq[..., 0:1], Ap_yiq[..., 0:1], B_yiq[..., 0:1]
            if self.cfg.remap_luminance:
                A_l, Ap_l = luminance_remap(A_l, Ap_l, B_l)
            return A_l, Ap_l, B_l, B_yiq[..., 1:3]
        return A.copy(), Ap.copy(), B.copy(), None

    def synthesize(self, A, Ap, B):
        cfg = self.cfg
        A_w, Ap_w, B_w, B_iq = self._to_working(A, Ap, B)

        pyrA = build_gaussian_pyramid(A_w, cfg.levels)
        pyrAp = build_gaussian_pyramid(Ap_w, cfg.levels)
        pyrB = build_gaussian_pyramid(B_w, cfg.levels)

        lapA = build_laplacian_pyramid(pyrA) if cfg.use_laplacian else None
        lapB = build_laplacian_pyramid(pyrB) if cfg.use_laplacian else None

        pyrBp = [
            np.zeros_like(pyrB[l][..., : Ap_w.shape[-1]]) for l in range(cfg.levels)
        ]
        src_maps = [None] * cfg.levels

        for l in range(cfg.levels):
            pyrBp[l], src_maps[l] = self._synthesize_level(
                l, pyrA, pyrAp, pyrB, pyrBp, src_maps, lapA, lapB
            )

        Bp_lum = pyrBp[-1]
        if cfg.use_luminance:
            Bp_rgb = yiq2rgb(np.concatenate([Bp_lum[..., 0:1], B_iq], axis=-1))
        else:
            Bp_rgb = Bp_lum
        return np.clip(Bp_rgb, 0.0, 1.0)

    def _synthesize_level(self, l, pyrA, pyrAp, pyrB, pyrBp, src_maps, lapA, lapB):
        cfg = self.cfg
        A_f, Ap_f, B_f = pyrA[l], pyrAp[l], pyrB[l]
        H, W = B_f.shape[:2]
        C = B_f.shape[-1]
        Ah, Aw = A_f.shape[:2]
        coarse = l > 0

        # Laplacian setup
        use_lap = cfg.use_laplacian and coarse
        if use_lap:
            La_f, Lb_f = lapA[l], lapB[l]
            lap_w = cfg.lap_weight / (La_f.std() + 1e-8)
        else:
            La_f = Lb_f = None
            lap_w = 0.0

        A_c = pyrA[l - 1] if coarse else None
        Ap_c = pyrAp[l - 1] if coarse else None
        src_feat = build_feature_vectors(
            A_f,
            Ap_f,
            A_c,
            Ap_c,
            cfg.fine_size,
            cfg.coarse_size,
            casual_filtered=True,
            fine_lap=La_f,
            lap_weight=lap_w,
        )
        ann = _build_ann(src_feat)

        fs, cs = cfg.fine_size, cfg.coarse_size
        wf = 1.0 / np.sqrt(fs * fs * C)

        # Use 'edge' (=np.clip) to match original _target_feature boundary handling
        Bf_patches = extract_neighborhoods(B_f, fs, pad_mode="edge") * wf  # (H, W, D1)

        if coarse:
            wc = 1.0 / np.sqrt(cs * cs * C)
            Bc_patches = _upsample_index(
                extract_neighborhoods(pyrB[l - 1], cs, pad_mode="edge") * wc, H, W
            )  # (H, W, D2)
            Bpc_patches = _upsample_index(
                extract_neighborhoods(pyrBp[l - 1], cs, pad_mode="edge") * wc, H, W
            )  # (H, W, D2)

        if use_lap:
            Lb_patches = extract_neighborhoods(Lb_f, fs, pad_mode="edge") * wf * lap_w

        causal_ofs = _causal_offsets(fs)  # list of (dy, dx)
        n_causal = len(causal_ofs)
        # pre-convert to arrays for fast indexing
        c_dy = np.array([o[0] for o in causal_ofs], dtype=np.intp)
        c_dx = np.array([o[1] for o in causal_ofs], dtype=np.intp)

        Bp_f = np.zeros((H, W, Ap_f.shape[-1]), dtype=np.float32)
        src_map = np.zeros((H, W, 2), dtype=np.int32)

        kappa_scale = cfg.kappa * (2.0 ** (l - (cfg.levels - 1)))
        bp_dim = fs * fs * C  # dimension of causal Bp patch

        for y in range(H):
            yy_all = np.clip(c_dy + y, 0, H - 1)

            for x in range(W):
                xx_all = np.clip(c_dx + x, 0, W - 1)
                bp_patch = np.zeros(bp_dim, dtype=np.float32)
                for i in range(n_causal):
                    bp_patch[i * C : (i + 1) * C] = Bp_f[yy_all[i], xx_all[i]]
                bp_patch *= wf

                parts = [Bf_patches[y, x], bp_patch]
                if coarse:
                    parts.append(Bc_patches[y, x])
                    parts.append(Bpc_patches[y, x])
                if use_lap:
                    parts.append(Lb_patches[y, x])
                q_feat = np.concatenate(parts)

                # ANN search
                d_app, p_app = _query_ann(ann, q_feat)
                py_app, px_app = divmod(p_app, Aw)

                # coherence match (Ashikhmin)
                best_d2 = np.inf
                best_py = best_px = -1
                for dy, dx in _COH_OFFSETS:
                    ry, rx = y + dy, x + dx
                    if ry < 0 or rx < 0 or rx >= W:
                        continue
                    sy, sx = int(src_map[ry, rx, 0]), int(src_map[ry, rx, 1])
                    cy, cx = sy - dy, sx - dx
                    if not (0 <= cy < Ah and 0 <= cx < Aw):
                        continue
                    diff = src_feat[cy * Aw + cx] - q_feat
                    d2 = np.dot(diff, diff)  # squared L2 — avoids sqrt
                    if d2 < best_d2:
                        best_d2 = d2
                        best_py, best_px = cy, cx

                # compare using squared distances (avoid sqrt in coherence)
                # original: d_coh <= d_app * (1+k)  ⇔  d_coh² <= d_app² * (1+k)²
                d_app2 = d_app * d_app
                thresh = 1.0 + kappa_scale
                if best_py >= 0 and best_d2 <= d_app2 * thresh * thresh:
                    py, px = best_py, best_px
                else:
                    py, px = py_app, px_app

                Bp_f[y, x] = Ap_f[py, px]
                src_map[y, x, 0] = py
                src_map[y, x, 1] = px

        return Bp_f, src_map


if __name__ == "__main__":
    import sys

    from PIL import Image

    def load(path):
        return np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0

    if len(sys.argv) == 5:
        A = load(sys.argv[1])
        Ap = load(sys.argv[2])
        B = load(sys.argv[3])
        out_path = sys.argv[4]
    else:
        from scipy.ndimage import gaussian_filter

        rng = np.random.default_rng(0)
        base = rng.random((64, 64, 3)).astype(np.float32)
        base = gaussian_filter(base, sigma=(1, 1, 0))
        A = base
        Ap = gaussian_filter(base, sigma=(2.5, 2.5, 0))
        B = gaussian_filter(rng.random((64, 64, 3)).astype(np.float32), sigma=(1, 1, 0))
        out_path = "output/demo_Bprime.png"

    cfg = ImageAnalogyConfig(levels=3, kappa=5.0, use_luminance=True)
    model = ImageAnalogies(cfg)
    Bp = model.synthesize(A, Ap, B)

    Image.fromarray((Bp * 255).clip(0, 255).astype(np.uint8)).save(out_path)
    print(f"完了: {out_path} に保存しました。")
