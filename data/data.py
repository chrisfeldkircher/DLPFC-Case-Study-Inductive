import numpy as np
import pandas as pd
import scanpy as sc
import matplotlib.pyplot as plt
import os
import json
from PIL import Image
from typing import Optional, Dict, Tuple, List
import torch
from torchvision import transforms


class DLPFC_Data:
    def __init__(
        self,
        dataRoot: str = "C:\\Users\\Chris PC\\Desktop\\Development\\Research\\DLPFC\\data\\Visium_DLPFC",
        n_top_genes: int = 3000,
        compute_hvg: bool = True,
        hvg_slides: Optional[List[str]] = None,
    ):
        if not os.path.exists(dataRoot):
            raise ValueError(f"Data root {dataRoot} does not exist")

        if not os.path.exists(os.path.join(dataRoot, "data")):
            raise ValueError(
                f"Data path {os.path.join(dataRoot, 'data')} does not exist"
            )

        if not os.path.exists(os.path.join(dataRoot, "DLPFC_annotations")):
            raise ValueError(
                f"Ground truth path {os.path.join(dataRoot, 'DLPFC_annotations')} does not exist"
            )

        self.dataRoot = dataRoot
        self.dataPath = os.path.join(self.dataRoot, "data")
        self.groundTruthPath = os.path.join(self.dataRoot, "DLPFC_annotations")
        self.groundTruthFiles = [
            file for file in os.listdir(self.groundTruthPath) if file.endswith(".txt")
        ]
        self.dataFiles = [
            file for file in os.listdir(self.dataPath) if file.endswith(".h5ad")
        ]
        self.n_top_genes = n_top_genes
        self.hvg_genes = None

        print(f"Loading data from {dataRoot}")
        print(f"Data path: {self.dataPath}")
        print(f"Ground truth path: {self.groundTruthPath}")
        print(f"Ground truth files: {self.groundTruthFiles}")
        print(f"Data files: {self.dataFiles}")

        self.data = {
            file.replace(".h5ad", ""): sc.read_h5ad(os.path.join(self.dataPath, file))
            for file in self.dataFiles
        }
        self.groundTruth = {
            file.replace("_truth.txt", ""): pd.read_csv(
                os.path.join(self.groundTruthPath, file),
                sep="\t",
                header=None,
                index_col=0,
            )
            for file in self.groundTruthFiles
        }

        if compute_hvg:
            self.process(hvg_slides=hvg_slides)

    def compute_global_hvg(self, slides: Optional[List[str]] = None) -> List[str]:
        if slides is None:
            slides = list(self.data.keys())

        print(f"\nComputing GLOBAL HVGs across {len(slides)} slides: {slides}")

        adatas_for_concat = []
        for sid in slides:
            adata = self.data[sid].copy()

            if "counts" not in adata.layers:
                adata.layers["counts"] = adata.X.copy()

            adata.obs["slide_id"] = sid
            adatas_for_concat.append(adata)

        combined = sc.concat(adatas_for_concat, join="inner")
        print(f"  Combined: {combined.n_obs} spots, {combined.n_vars} common genes")

        combined.raw = combined.copy()

        sc.pp.normalize_total(combined, target_sum=1e4)
        sc.pp.log1p(combined)

        sc.pp.highly_variable_genes(
            combined,
            flavor="seurat_v3",
            n_top_genes=self.n_top_genes,
            batch_key="slide_id",
        )

        hvg_mask = combined.var["highly_variable"]
        hvg_genes = combined.var_names[hvg_mask].tolist()

        print(f"  Selected {len(hvg_genes)} HVGs")

        for sid in self.data.keys():
            missing = set(hvg_genes) - set(self.data[sid].var_names)
            if missing:
                print(
                    f"  WARNING: {sid} missing {len(missing)} HVGs, will use intersection"
                )
                hvg_genes = [g for g in hvg_genes if g in self.data[sid].var_names]

        print(f"  Final HVG count (present in all slides): {len(hvg_genes)}")
        return hvg_genes

    def apply_hvg_subset(self, hvg_genes: List[str]):
        self.hvg_genes = hvg_genes

        for slide_id in self.data.keys():

            adata = self.data[slide_id]

            if "counts" not in adata.layers:
                adata.layers["counts"] = adata.X.copy()

            adata.raw = adata.copy()

            sc.pp.normalize_total(adata, target_sum=1e4)
            sc.pp.log1p(adata)

            self.data[slide_id] = adata[:, hvg_genes].copy()

            sc.tl.pca(self.data[slide_id], n_comps=50, svd_solver="arpack")

        self._verify_gene_alignment()

    def _verify_gene_alignment(self):

        slide_ids = list(self.data.keys())
        ref_genes = list(self.data[slide_ids[0]].var_names)

        print("\nVerifying gene alignment across slides...")
        for sid in slide_ids[1:]:
            other_genes = list(self.data[sid].var_names)
            if ref_genes != other_genes:
                raise ValueError(
                    f"Gene mismatch! {slide_ids[0]} vs {sid}\n"
                    f"First 10 genes in {slide_ids[0]}: {ref_genes[:10]}\n"
                    f"First 10 genes in {sid}: {other_genes[:10]}"
                )

        print(f"  ✓ All {len(slide_ids)} slides have identical gene order")
        print(f"  First 5 genes: {ref_genes[:5]}")
        print(f"  Last 5 genes: {ref_genes[-5:]}")

    def process(self, hvg_slides: Optional[List[str]] = None):
        for slide_id in self.data.keys():
            if slide_id in self.groundTruth:
                self.groundTruth[slide_id].columns = ["Ground Truth"]
                self.data[slide_id].obs["Ground Truth"] = self.groundTruth[
                    slide_id
                ].loc[self.data[slide_id].obs_names, "Ground Truth"]
            else:
                raise KeyError(f"No ground truth file found for {slide_id}")

        hvg_genes = self.compute_global_hvg(slides=hvg_slides)

        self.apply_hvg_subset(hvg_genes)

    def recompute_hvg_for_loo(self, test_slide: str) -> List[str]:
        train_slides = [s for s in self.data.keys() if s != test_slide]
        return self.compute_global_hvg(slides=train_slides)

    @property
    def all_slides(self) -> List[str]:

        return list(self.data.keys())

    def save(self):
        for slide_id in self.data.keys():
            self.data[slide_id].write_h5ad(
                os.path.join(self.dataPath, f"{slide_id}.h5ad")
            )

    def plot(self):
        for slide_id in self.data.keys():
            plt.rcParams["figure.figsize"] = (3, 3)
            sc.pl.spatial(self.data[slide_id], img_key="hires", color=["Ground Truth"])
            plt.savefig(os.path.join(self.dataPath, f"{slide_id}.png"))
            plt.close()

    def plot_pca(self):
        for slide_id in self.data.keys():
            plt.rcParams["figure.figsize"] = (3, 3)
            sc.pl.pca(self.data[slide_id], color=["Ground Truth"])
            plt.savefig(os.path.join(self.dataPath, f"{slide_id}.png"))
            plt.close()


class DLPFC_DataLOO:
    def __init__(
        self,
        dataRoot: str = "C:\\Users\\Chris PC\\Desktop\\Development\\Research\\DLPFC\\data\\Visium_DLPFC",
    ):
        self.dataRoot = dataRoot
        self._base_data = None

    def _load_raw(self):

        if self._base_data is None:
            self._base_data = DLPFC_Data(dataRoot=self.dataRoot, compute_hvg=False)

            for slide_id in self._base_data.data.keys():
                if slide_id in self._base_data.groundTruth:
                    self._base_data.groundTruth[slide_id].columns = ["Ground Truth"]
                    self._base_data.data[slide_id].obs["Ground Truth"] = (
                        self._base_data.groundTruth[slide_id].loc[
                            self._base_data.data[slide_id].obs_names, "Ground Truth"
                        ]
                    )
        return self._base_data

    def get_loo_fold(
        self, test_slide: str, n_top_genes: int = 3000
    ) -> Tuple[Dict, "sc.AnnData", List[str]]:

        base = self._load_raw()
        all_slides = list(base.data.keys())
        train_slides = [s for s in all_slides if s != test_slide]

        print(f"\n{'='*60}")
        print(f"LOO Fold: test={test_slide}, train={train_slides}")
        print(f"{'='*60}")

        loo_data = DLPFC_Data(
            dataRoot=self.dataRoot,
            n_top_genes=n_top_genes,
            compute_hvg=True,
            hvg_slides=train_slides,
        )

        train_data_dict = {s: loo_data.data[s] for s in train_slides}
        test_adata = loo_data.data[test_slide]
        hvg_genes = loo_data.hvg_genes

        return train_data_dict, test_adata, hvg_genes

    def save(self):
        for slide_id in self.data.keys():
            self.data[slide_id].write_h5ad(
                os.path.join(self.dataPath, f"{slide_id}.h5ad")
            )

    def plot(self):
        for slide_id in self.data.keys():
            plt.rcParams["figure.figsize"] = (3, 3)
            sc.pl.spatial(self.data[slide_id], img_key="hires", color=["Ground Truth"])
            plt.savefig(os.path.join(self.dataPath, f"{slide_id}.png"))
            plt.close()

    def plot_pca(self):
        for slide_id in self.data.keys():
            plt.rcParams["figure.figsize"] = (3, 3)
            sc.pl.pca(self.data[slide_id], color=["Ground Truth"])
            plt.savefig(os.path.join(self.dataPath, f"{slide_id}.png"))
            plt.close()


class DLPFC_ImageLoader:
    def __init__(
        self,
        image_root: str = "C:\\Users\\Chris PC\\Desktop\\Development\\Research\\DLPFC\\data\\HumanPilot\\10X",
        cache_dir: Optional[str] = None,
        crop_size: int = 224,
        use_hires: bool = True,
    ):
        self.image_root = image_root
        self.cache_dir = cache_dir
        self.crop_size = crop_size
        self.use_hires = use_hires

        if cache_dir is not None:
            os.makedirs(cache_dir, exist_ok=True)

        self.transform = transforms.Compose(
            [
                transforms.Resize(crop_size),
                transforms.CenterCrop(crop_size),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)
                ),
            ]
        )

    def load_image(self, slide_id: str) -> Tuple[Image.Image, dict, np.ndarray]:

        slide_dir = os.path.join(self.image_root, slide_id)

        img_name = (
            "tissue_hires_image.png" if self.use_hires else "tissue_lowres_image.png"
        )
        img_path = os.path.join(slide_dir, img_name)
        image = Image.open(img_path).convert("RGB")

        sf_path = os.path.join(slide_dir, "scalefactors_json.json")
        with open(sf_path, "r") as f:
            scale_factors = json.load(f)

        pos_path = os.path.join(slide_dir, "tissue_positions_list.txt")
        positions = pd.read_csv(
            pos_path,
            header=None,
            names=[
                "barcode",
                "in_tissue",
                "array_row",
                "array_col",
                "pixel_row",
                "pixel_col",
            ],
        )

        positions = positions[positions["in_tissue"] == 1]

        spot_coords_pixel = positions[["pixel_col", "pixel_row"]].values.astype(float)

        if self.use_hires:
            scale = scale_factors["tissue_hires_scalef"]
        else:
            scale = scale_factors["tissue_lowres_scalef"]

        spot_coords_pixel = spot_coords_pixel * scale

        return image, scale_factors, spot_coords_pixel, positions["barcode"].values

    def extract_crops(
        self,
        image: Image.Image,
        spot_coords: np.ndarray,
        crop_size_pixels: Optional[int] = None,
    ) -> torch.Tensor:
        if crop_size_pixels is None:

            crop_size_pixels = self.crop_size * 2

        img_array = np.array(image)
        h, w = img_array.shape[:2]

        crops = []
        for x, y in spot_coords:

            x1 = int(max(0, x - crop_size_pixels // 2))
            y1 = int(max(0, y - crop_size_pixels // 2))
            x2 = int(min(w, x + crop_size_pixels // 2))
            y2 = int(min(h, y + crop_size_pixels // 2))

            crop = img_array[y1:y2, x1:x2]

            if crop.shape[0] < crop_size_pixels or crop.shape[1] < crop_size_pixels:
                padded = np.zeros(
                    (crop_size_pixels, crop_size_pixels, 3), dtype=np.uint8
                )
                padded[: crop.shape[0], : crop.shape[1]] = crop
                crop = padded

            crop_pil = Image.fromarray(crop)
            crop_tensor = self.transform(crop_pil)
            crops.append(crop_tensor)

        return torch.stack(crops)

    def compute_uni2h_features(
        self,
        slide_id: str,
        adata,
        encoder=None,
        device: str = "cuda",
        batch_size: int = 32,
        force_recompute: bool = False,
        use_amp: bool = True,
        pin_memory: bool = True,
    ) -> torch.Tensor:

        device = (
            torch.device(device) if not isinstance(device, torch.device) else device
        )
        use_cuda = device.type == "cuda"

        cache_metadata = {
            "enc_name": "uni2-h",
            "crop_size": self.crop_size,
            "use_hires": self.use_hires,
            "transform_mean": (0.485, 0.456, 0.406),
            "transform_std": (0.229, 0.224, 0.225),
            "feature_dim": 1536,
        }

        if self.cache_dir is not None and not force_recompute:
            cache_path = os.path.join(self.cache_dir, f"{slide_id}_uni2h_features.pt")
            if os.path.exists(cache_path):
                cached = torch.load(cache_path, map_location="cpu", weights_only=False)

                if "barcodes" in cached and list(cached["barcodes"]) == list(
                    adata.obs_names
                ):

                    if "metadata" in cached:
                        cached_meta = cached["metadata"]
                        meta_match = all(
                            cached_meta.get(k) == v for k, v in cache_metadata.items()
                        )
                        if not meta_match:
                            print(
                                f"  Cache metadata mismatch for {slide_id}, recomputing..."
                            )
                        else:
                            print(f"  Loaded cached UNI2-h features for {slide_id}")
                            return cached["features"]
                    else:

                        print(
                            f"  Legacy cache without metadata for {slide_id}, recomputing..."
                        )

        if encoder is None:
            from model.DINOv2.UNI.uni.get_encoder import get_encoder

            encoder, _ = get_encoder(enc_name="uni2-h", device=device)

        encoder.eval()

        image, scale_factors, spot_coords_pixel, barcodes = self.load_image(slide_id)

        barcode_to_coord = {bc: coord for bc, coord in zip(barcodes, spot_coords_pixel)}

        adata_barcodes = adata.obs_names.tolist()
        ordered_coords = []
        valid_mask = []

        for bc in adata_barcodes:
            if bc in barcode_to_coord:
                ordered_coords.append(barcode_to_coord[bc])
                valid_mask.append(True)
            else:

                ordered_coords.append([0, 0])
                valid_mask.append(False)

        ordered_coords = np.array(ordered_coords)
        valid_mask = np.array(valid_mask)

        print(
            f"  {slide_id}: {valid_mask.sum()}/{len(valid_mask)} spots have image data"
        )

        crops = self.extract_crops(image, ordered_coords)
        if pin_memory and use_cuda:
            crops = crops.pin_memory()

        features = []
        with torch.inference_mode():
            for i in range(0, len(crops), batch_size):
                batch = crops[i : i + batch_size]
                if use_cuda:
                    batch = batch.to(device, non_blocking=True)
                else:
                    batch = batch.to(device)

                with torch.cuda.amp.autocast(enabled=use_amp and use_cuda):
                    out = encoder(batch)

                if isinstance(out, dict):

                    if "x_norm_clstoken" in out:
                        batch_features = out["x_norm_clstoken"]
                    elif "x_norm" in out:
                        batch_features = out["x_norm"]
                    elif "cls_token" in out:
                        batch_features = out["cls_token"]
                    else:

                        batch_features = list(out.values())[0]
                elif isinstance(out, tuple):
                    batch_features = out[0]
                else:
                    batch_features = out

                if batch_features.dim() == 3:
                    batch_features = batch_features[:, 0]

                features.append(batch_features.float().cpu())

        features = torch.cat(features, dim=0)

        features[~valid_mask] = 0

        if self.cache_dir is not None:
            cache_path = os.path.join(self.cache_dir, f"{slide_id}_uni2h_features.pt")
            torch.save(
                {
                    "features": features,
                    "barcodes": adata_barcodes,
                    "valid_mask": valid_mask,
                    "metadata": cache_metadata,
                },
                cache_path,
            )
            print(f"  Cached UNI2-h features to {cache_path}")

        return features

    def precompute_all_features(
        self,
        dlpfc_data,
        device: str = "cuda",
        batch_size: int = 32,
        force_recompute: bool = False,
        use_amp: bool = True,
        pin_memory: bool = True,
    ) -> Dict[str, torch.Tensor]:
        from model.DINOv2.UNI.uni.get_encoder import get_encoder

        encoder, _ = get_encoder(enc_name="uni2-h", device=device)

        features_dict = {}
        for slide_id, adata in dlpfc_data.data.items():
            print(f"Computing UNI2-h features for {slide_id}...")
            features = self.compute_uni2h_features(
                slide_id=slide_id,
                adata=adata,
                encoder=encoder,
                device=device,
                batch_size=batch_size,
                force_recompute=force_recompute,
                use_amp=use_amp,
                pin_memory=pin_memory,
            )
            features_dict[slide_id] = features

        return features_dict


def create_extended_edge_features(
    edge_index: torch.Tensor,
    edge_weights: torch.Tensor,
    pos: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:

    src, dst = edge_index[0], edge_index[1]

    dx = pos[dst, 0] - pos[src, 0]
    dy = pos[dst, 1] - pos[src, 1]

    r = torch.sqrt(dx**2 + dy**2)
    median_r = r.median() + eps
    dx_norm = dx / median_r
    dy_norm = dy / median_r
    r_norm = r / median_r

    cos_theta = dx / (r + eps)
    sin_theta = dy / (r + eps)

    w = edge_weights if edge_weights.dim() == 1 else edge_weights.squeeze()
    log_w = torch.log(w + eps)

    edge_features = torch.stack(
        [w, log_w, dx_norm, dy_norm, r_norm, cos_theta, sin_theta], dim=1
    )

    return edge_features


def sanity_check_gene_alignment(data_dict: Dict) -> bool:
    slide_ids = list(data_dict.keys())
    if len(slide_ids) < 2:
        print("  Only 1 slide, skipping alignment check")
        return True

    ref_genes = list(data_dict[slide_ids[0]].var_names)
    print(f"\nSanity Check: Gene Alignment")
    print(f"  Reference slide: {slide_ids[0]}")
    print(f"  Number of genes: {len(ref_genes)}")
    print(f"  First 5 genes: {ref_genes[:5]}")

    for sid in slide_ids[1:]:
        other_genes = list(data_dict[sid].var_names)
        if ref_genes != other_genes:

            for i, (g1, g2) in enumerate(zip(ref_genes, other_genes)):
                if g1 != g2:
                    raise ValueError(
                        f"Gene mismatch at index {i}!\n"
                        f"  {slide_ids[0]}: {g1}\n"
                        f"  {sid}: {g2}"
                    )
            if len(ref_genes) != len(other_genes):
                raise ValueError(
                    f"Gene count mismatch!\n"
                    f"  {slide_ids[0]}: {len(ref_genes)}\n"
                    f"  {sid}: {len(other_genes)}"
                )

    print(f"  ✓ All {len(slide_ids)} slides have identical gene order")
    return True


def sanity_check_embedding_distribution(
    embeddings_dict: Dict[str, np.ndarray],
    check_collapse: bool = True,
    check_slide_mixing: bool = True,
) -> Dict:
    print(f"\nSanity Check: Embedding Distribution")

    stats = {}

    for sid, emb in embeddings_dict.items():
        per_dim_var = np.var(emb, axis=0)
        stats[sid] = {
            "mean_per_dim_var": np.mean(per_dim_var),
            "min_per_dim_var": np.min(per_dim_var),
            "global_mean": np.mean(emb),
            "global_std": np.std(emb),
        }
        print(
            f"  {sid}: var={stats[sid]['mean_per_dim_var']:.4f}, "
            f"min_var={stats[sid]['min_per_dim_var']:.4f}, "
            f"mean={stats[sid]['global_mean']:.4f}"
        )

    if check_collapse:
        for sid, s in stats.items():
            if s["mean_per_dim_var"] < 1e-4:
                print(f"  WARNING: {sid} has very low variance - possible collapse!")
            if s["min_per_dim_var"] < 1e-6:
                print(f"  WARNING: {sid} has dead dimensions (min_var < 1e-6)")

    if check_slide_mixing and len(embeddings_dict) > 1:

        means = np.array([s["global_mean"] for s in stats.values()])
        mean_spread = np.std(means)
        print(f"  Cross-slide mean spread: {mean_spread:.4f}")
        if mean_spread > 0.5:
            print(
                f"  WARNING: Large cross-slide mean spread - embeddings may be slide-specific!"
            )

    print(f"  ✓ Embedding distribution check complete")
    return stats


def print_loo_summary(results_df, model_col="model", metric_cols=None):

    if metric_cols is None:
        metric_cols = ["ARI", "NMI", "ACC"]

    print("\n" + "=" * 70)
    print("LEAVE-ONE-OUT EVALUATION SUMMARY")
    print("=" * 70)

    for metric in metric_cols:
        print(f"\n{metric}:")
        pivot = results_df.pivot(index="slide", columns=model_col, values=metric)
        print(pivot.round(4).to_string())

    print("\n--- Mean ± Std ---")
    summary = results_df.groupby(model_col)[metric_cols].agg(["mean", "std"])
    print(summary.round(4).to_string())

    print("=" * 70)
