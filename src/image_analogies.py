from dataclasses import dataclass

import numpy as np
from skimage.color import rgb2yiq, yiq2rgb
from skimage.transform import pyramid_gaussian, resize
from sklearn.neighbors import NearestNeighbors


def build_gaussian_pyramid(image: np.ndarray, levels: int) -> list[np.ndarray]:
    pyr = list(
        pyramid_gaussian(image, max_layer=levels - 1, downscale=2, channel_axis=-1)
    )
    # See https://scikit-image.org/docs/0.25.x/auto_examples/transform/plot_pyramid.html for details of pyramid_gaussian.
    pyr = pyr[::-1]
    return [np.atleast_3d(p).astype(np.float32) for p in pyr]


def build_laplacian_pyramid(pyr: list[np.ndarray]) -> list[np.ndarray]:
    """
    Builds a Laplacian pyramid from a Gaussian pyramid (ordered coarse -> fine,
    matching the output of build_gaussian_pyramid).

    L[l] = G[l] - upsample(G[l-1]) for l >= 1.
    L[0] (the coarsest level) is set to zeros: no coarser level exists to
    subtract, and using G[0] itself would just duplicate the Gaussian feature.
    """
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
    """
    Remaps the luminance of A and Ap to match the mean and standard deviation of B.
    """
    muA, sigmaA = A_lum.mean(), A_lum.std()
    muB, sigmaB = B_lum.mean(), B_lum.std()
    scale = sigmaB / sigmaA
    A_out = (A_lum - muA) * scale + muB
    Ap_out = (Ap_lum - muA) * scale + muB
    return A_out, Ap_out


def extract_neighborhoods(
    image: np.ndarray, size: int, casual: bool = False
) -> np.ndarray:
    """
    Extracts neighborhoods of a given size from an image.

    Parameters
    ----------
    image : np.ndarray
        Input image of shape (H, W, C).
    size : int
        Size of the neighborhood (must be odd).
    casual : bool, optional
        If True, only consider the upper-left part of the neighborhood (for causal processing).
        This is used for Bp in the image analogies algorithm. Default is False.

    Returns
    -------
    np.ndarray
        An array of shape (H, W, size * size * C) containing the extracted neighborhoods for each pixel in the image.
    """

    H, W, C = image.shape
    pad = size // 2
    padded_image = np.pad(image, ((pad, pad), (pad, pad), (0, 0)), mode="reflect")
    patches = np.zeros((H, W, size * size * C), dtype=np.float32)
    for dy in range(size):
        for dx in range(size):
            patches[:, :, (dy * size + dx) * C : (dy * size + dx + 1) * C] = (
                padded_image[dy : dy + H, dx : dx + W, :]
            )

    if casual:
        mask = np.ones((size, size), dtype=np.float32)
        center = size * size // 2
        flat = mask.reshape(-1)
        flat[center:] = 0.0
        mask = flat.reshape(size, size)
        w = np.repeat(mask.reshape(-1), C)
        patches *= w[None, None, :]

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
    """
    Concatenates fine A, fine Ap, coarse A, and coarse Ap neighborhoods into a single feature vector for each pixel, corresponding to F(p) in the paper.

    If fine_lap is given, its neighborhoods (Laplacian pyramid coefficients of
    the unfiltered image at the current level) are appended with weight
    lap_weight. The same lap_weight MUST be used on the target side.
    """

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
    return feat.reshape(
        -1, feat.shape[-1]
    )  # Flatten to (H*W, D) for nearest neighbor search.


def _upsample_index(coarse_patches: np.ndarray, H: int, W: int) -> np.ndarray:
    """
    Upsamples the coarse patches to match the size of the fine image by nearest neighbor indexing.
    """
    ch, cw = coarse_patches.shape[:2]
    ys = (np.arange(H) * ch // H).clip(0, ch - 1)
    xs = (np.arange(W) * cw // W).clip(0, cw - 1)
    return coarse_patches[ys][:, xs]


def _per_scale_normalize(feat: np.ndarray) -> np.ndarray:
    """
    Normalizes the feature vectors for each pixel to have unit length (L2 normalization)."""
    norm = np.linalg.norm(feat, axis=-1, keepdims=True) + 1e-8
    return feat / norm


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
        """
        Converts the input images A, Ap, and B to a working color space (YIQ) if use_luminance is True.
        """
        if self.cfg.use_luminance:
            A_yiq, Ap_yiq, B_yiq = rgb2yiq(A), rgb2yiq(Ap), rgb2yiq(B)
            A_l = A_yiq[..., 0:1]
            Ap_l = Ap_yiq[..., 0:1]
            B_l = B_yiq[..., 0:1]
            if self.cfg.remap_luminance:
                A_l2, Ap_l2 = luminance_remap(A_l, Ap_l, B_l)
                A_l, Ap_l = A_l2, Ap_l2
            # Keep the color difference (I, Q) of B' for later use, as it will be reused from B.
            B_iq = B_yiq[..., 1:3]
            return A_l, Ap_l, B_l, B_iq
        else:
            return A.copy(), Ap.copy(), B.copy(), None

    def synthesize(self, A, Ap, B):
        """
        Synthesizes the output image B' given input images A, Ap, and B.
        """
        cfg = self.cfg
        A_w, Ap_w, B_w, B_iq = self._to_working(A, Ap, B)

        pyrA = build_gaussian_pyramid(A_w, cfg.levels)
        pyrAp = build_gaussian_pyramid(Ap_w, cfg.levels)
        pyrB = build_gaussian_pyramid(B_w, cfg.levels)

        if cfg.use_laplacian:
            lapA = build_laplacian_pyramid(pyrA)
            lapB = build_laplacian_pyramid(pyrB)
        else:
            lapA = lapB = None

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
            Bp_yiq = np.concatenate([Bp_lum[..., 0:1], B_iq], axis=-1)
            Bp_rgb = yiq2rgb(Bp_yiq)
        else:
            Bp_rgb = Bp_lum
        return np.clip(Bp_rgb, 0.0, 1.0)

    def _synthesize_level(self, l, pyrA, pyrAp, pyrB, pyrBp, src_maps, lapA, lapB):
        cfg = self.cfg
        A_f, Ap_f, B_f = pyrA[l], pyrAp[l], pyrB[l]
        H, W = B_f.shape[:2]

        coarse = l > 0

        # Laplacian is undefined at the coarsest level (l == 0).
        use_lap = cfg.use_laplacian and coarse
        if use_lap:
            La_f, Lb_f = lapA[l], lapB[l]
            # Per-level amplitude normalization. The SAME scale must be applied
            # to both source (A) and target (B) sides, so it is computed from A only.
            lap_w = cfg.lap_weight / (La_f.std() + 1e-8)
        else:
            La_f, Lb_f, lap_w = None, None, 0.0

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
        nn = NearestNeighbors(n_neighbors=1, algorithm="kd_tree").fit(src_feat)

        Bp_f = np.zeros((H, W, Ap_f.shape[-1]), dtype=np.float32)
        src_map = np.zeros((H, W, 2), dtype=np.int32)

        Ah, Aw = A_f.shape[:2]

        B_c = pyrB[l - 1] if coarse else None
        Bp_c = pyrBp[l - 1] if coarse else None

        kappa_scale = cfg.kappa * (2.0 ** (l - (cfg.levels - 1)))

        for y in range(H):
            for x in range(W):
                q_feat = self._target_feature(
                    l, x, y, B_f, Bp_f, B_c, Bp_c, coarse, Lb_f, lap_w
                )

                # ANN
                d_app, idx = nn.kneighbors(q_feat[None, :], return_distance=True)
                d_app = float(d_app[0, 0])
                p_app = int(idx[0, 0])
                py_app, px_app = divmod(p_app, Aw)

                # Ashikhmin
                p_coh, d_coh = self._coherence_match(
                    x, y, src_map, src_feat, q_feat, Aw, Ah, W
                )

                if p_coh is not None and d_coh <= d_app * (1.0 + kappa_scale):
                    py, px = p_coh
                else:
                    py, px = py_app, px_app

                Bp_f[y, x] = Ap_f[py, px]
                src_map[y, x] = (py, px)

        return Bp_f, src_map

    def _target_feature(
        self, l, x, y, B_f, Bp_f, B_c, Bp_c, coarse, Lb_f=None, lap_w=0.0
    ):
        cfg = self.cfg
        fs, cs = cfg.fine_size, cfg.coarse_size
        C = B_f.shape[-1]

        def w(size):
            return 1.0 / np.sqrt(size * size * C)

        def patch(img, cx, cy, size, causal_cut=False):
            pad = size // 2
            H, W, C = img.shape
            vals = np.zeros(size * size * C, dtype=np.float32)
            k = 0
            for dy in range(-pad, pad + 1):
                for dx in range(-pad, pad + 1):
                    yy = np.clip(cy + dy, 0, H - 1)
                    xx = np.clip(cx + dx, 0, W - 1)
                    if causal_cut:
                        if (dy > 0) or (dy == 0 and dx >= 0):
                            k += C
                            continue
                    vals[k : k + C] = img[yy, xx]
                    k += C
            return vals

        parts = [patch(B_f, x, y, fs) * w(fs)]
        parts.append(patch(Bp_f, x, y, fs, causal_cut=True) * w(fs))
        if coarse:
            cx, cy = x // 2, y // 2
            parts.append(patch(B_c, cx, cy, cs) * w(cs))
            parts.append(patch(Bp_c, cx, cy, cs) * w(cs))
        if Lb_f is not None:
            parts.append(patch(Lb_f, x, y, fs) * w(fs) * lap_w)
        return np.concatenate(parts)

    def _coherence_match(self, x, y, src_map, src_feat, q_feat, Aw, Ah, W):
        """
        Ashikhmin's coherence match. For each pixel (x, y) in B, we look at its neighbors (x + dx, y + dy) in Bp that have already been synthesized. For each neighbor, we find the corresponding source pixel (sx, sy) in A and Ap using src_map. We then compute the candidate source pixel (cx, cy) for the current pixel (x, y) as:
        p_coh = s(r) + (q - r)
        """
        best_d = np.inf
        best_p = None
        for dy in range(-2, 1):
            for dx in range(-2, 3):
                if dy == 0 and dx >= 0:
                    continue
                ry, rx = y + dy, x + dx
                if ry < 0 or rx < 0 or rx >= W:
                    continue
                sy, sx = src_map[ry, rx]
                cand_y = sy - dy
                cand_x = sx - dx
                if not (0 <= cand_y < Ah and 0 <= cand_x < Aw):
                    continue
                cand_idx = cand_y * Aw + cand_x
                d = np.linalg.norm(src_feat[cand_idx] - q_feat)
                if d < best_d:
                    best_d = d
                    best_p = (cand_y, cand_x)
        return best_p, best_d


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
