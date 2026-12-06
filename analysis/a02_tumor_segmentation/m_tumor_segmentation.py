import os
import sys

# Get the directory where the current script resides
script_dir = os.path.dirname(os.path.abspath(__file__))

# Add a relative subdirectory to sys.path
relative_path = os.path.join(script_dir, '../../')
sys.path.append(relative_path)
# 24 Nov 2026: one checkpoints folder for every model (--checkpoint_dir); each model's weights live in <checkpoint_dir>/<Model>/
CHECKPOINT_DIR = os.path.join(relative_path, 'checkpoints')

import time
import zlib
import pathlib
import argparse
import logging
import numpy as np

from analysis.a01_data_preprocessiong.m_prepare_dataset_info import prepare_MAMAMIA_info
from analysis.a01_data_preprocessiong.m_prepare_dataset_info import prepare_TCGA_radiology_info
from analysis.a01_data_preprocessiong.m_prepare_dataset_info import prepare_CPTAC_radiology_info
from analysis.a01_data_preprocessiong.m_prepare_dataset_info import prepare_R2Seg_info
from analysis.a01_data_preprocessiong.m_prepare_dataset_info import prepare_ODELIA_info, odelia_name
from analysis.a01_data_preprocessiong.m_prepare_dataset_info import prepare_CancerVerseMini_info
from analysis.a01_data_preprocessiong.m_prepare_dataset_info import prepare_MerlinMini_info
logger = logging.getLogger(__name__)


def _image_name(img_path, dataset):
    """output stem of one image. R2Seg: '<collection>/<stem>' (stems such as FLARE23_xxxx repeat across collections);
    MAMA-MIA: the case id; <dataset>_NIFTI layouts: the path below that folder; otherwise the file stem.
    CancerVerseMini: the case folder (every image is <CV id>/ct.nii.gz); MerlinMini: the file stem."""
    p = str(img_path)
    if dataset == 'CancerVerseMini':
        return pathlib.Path(p).parent.name
    if dataset == 'R2Seg':
        pp = pathlib.Path(p)
        return f"{pp.parent.parent.name}/{pp.name.replace('.nii.gz', '')}"
    if dataset == 'ODELIA':                       # '<centre>/<UID>/<sequence>' (relative path without data/)
        return odelia_name(p)
    if '/MAMA-MIA/' in p:
        return pathlib.Path(p).name.replace("_0001.nii.gz", "")
    if f'/{dataset}_NIFTI/' in p:
        return p.split(f'/{dataset}_NIFTI/')[-1].replace(".nii.gz", "")
    return pathlib.Path(p).name.replace(".nii.gz", "")

def _nifti_problem(path):
    """None when the NIfTI file can be read completely, otherwise a short reason (6 Dec 2026).
    Reads the file once in chunks (little memory): catches truncated or corrupt gzip streams and files that hold less
    voxel data than the header declares, e.g. after an interrupted copy."""
    import gzip
    import nibabel as nib
    try:
        img = nib.load(str(path))
        hdr = img.header
        # the offset of the voxel data comes from the array proxy (the loaded header reports 0)
        expected = int(getattr(img.dataobj, 'offset', 0)) + int(np.prod(hdr.get_data_shape())) * hdr.get_data_dtype().itemsize
        n = 0
        with (gzip.open if str(path).endswith('.gz') else open)(str(path), 'rb') as f:
            while True:
                chunk = f.read(1 << 24)
                if not chunk:
                    break
                n += len(chunk)
        if n < expected:
            return f'{n} bytes in the file, {expected} expected'
    except Exception as exc:          # this function only answers "can it be read"
        return (str(exc).strip().splitlines() or [type(exc).__name__])[0]
    return None


def extract_radiology_segmentation(
        dataset,
        seg_obj,
        img_paths, 
        text_prompts,
        model_mode, 
        save_dir,
        modality='CT',
        site='kidney',
        meta_list=None,
        img_format='nifti',
        beta_params=None,
        keep_largest=False,
        prompt_ensemble=False,
        save_radiomics=False,
        zoom_in=False,
        device=None,
        skip_exist=False,
        ts_task=None,
        ts_fast=False,
        ts_extra_tasks=None,
        ts_roi_subset=None,
        ts_threads=4,
        ts_body_seg=False,
        voxtell_prompt_batch=0,
        nni_prompts_dir=None,
        nni_variants=('P1', 'P2', 'P3', 'P4'),
    ):
    """extract segmentation from radiology images
    Args:
        dataset (str): name of dataset
        img_paths (list): a list of image paths
        text_prompts (list): a list of text prompts
        class_name (str): target of segmentation
        model_mode (str): name of segmentation model
        save_dir (str): directory of saving masks
        is_CT (bool): if the modality is CT
        site (str): the site of scan, such as kidney
        img_format (str): only support nifti or dicom
    """
    if model_mode == "BiomedParse":
        _ = extract_BiomedParse_segmentation(
            dataset,
            seg_obj,
            img_paths,
            text_prompts,
            save_dir,
            format=img_format,
            modality=modality,
            site=site,
            meta_list=meta_list,
            beta_params=beta_params,
            keep_largest=keep_largest,
            prompt_ensemble=prompt_ensemble,
            save_radiomics=save_radiomics,
            zoom_in=zoom_in,
            device=device or "gpu",
            skip_exist=skip_exist
        )
    elif model_mode == "VoxTell":
        extract_VoxTell_segmentation(
            dataset=dataset,
            seg_obj=seg_obj,
            img_paths=img_paths,
            text_prompts=text_prompts,
            prompt_batch=voxtell_prompt_batch,
            save_dir=save_dir,
            format=img_format,
            site=site,
            keep_largest=keep_largest,
            prompt_ensemble=prompt_ensemble,
            device=device,
            skip_exist=skip_exist,
        )
    elif model_mode == "nnInteractive":
        extract_nnInteractive_segmentation(
            dataset=dataset,
            img_paths=img_paths,
            save_dir=save_dir,
            prompts_dir=nni_prompts_dir,
            variants=nni_variants,
            device=device,
            skip_exist=skip_exist,
        )
    elif model_mode == "TotalSegmentator":
        extract_TotalSegmentator_segmentation(
            dataset=dataset,
            seg_obj=seg_obj,
            img_paths=img_paths,
            save_dir=save_dir,
            format=img_format,
            modality=modality,
            site=site,
            keep_largest=keep_largest,
            prompt_ensemble=prompt_ensemble,
            device=device,
            skip_exist=skip_exist,
            task=ts_task,
            fast=ts_fast,
            extra_tasks=ts_extra_tasks,
            roi_subset=ts_roi_subset,
            nr_threads_resample=ts_threads,
            nr_threads_save=ts_threads,
            body_seg=ts_body_seg,
        )
    else:
        raise ValueError(f"Invalid model mode: {model_mode}")
    return

def extract_BiomedParse_segmentation(dataset, seg_obj, img_paths, text_prompts, save_dir,
                                  format='nifti', modality='MR', site='breast', 
                                  meta_list=None, beta_params=None, keep_largest=False,
                                  prompt_ensemble=False, save_radiomics=False,
                                  zoom_in=False, device="gpu", skip_exist=False):
    """extracting radiomic features slice by slice in a size of (1024, 1024)
        dataset: name of dataset
        img_paths: a list of paths for single-phase images
            or a list of lists, where each list has paths of multi-phase images.
            For multi-phase images, only nifti format is allowed.
        text_prompts: a list of strings with the same length as the img_paths
        meta_list (list): a list of imaging metadata, 
            such as 'field_strength', 'bilateral', 'scanner_manufacturer'
        prompt_ensemble: if true, use prompt ensemble
        beta_params: the parameters of Beta distribution,
            if provided, it would be used to compute p-values of segmented objects
            if p-value is less than alpha, i.e., 0.05, the object would be removed
    """

    # BiomedParse is installed in a separate environment. Keep its imports local
    # so selecting VoxTell does not require any BiomedParse dependencies.
    import json
    import nibabel as nib
    import torch
    from PIL import Image
    from peft import LoraConfig, get_peft_model

    logging.getLogger("modeling").setLevel(logging.ERROR)
    from modeling.BaseModel import BaseModel
    from modeling import build_model
    from utilities.distributed import init_distributed
    from utilities.arguments import load_opt_from_config_files
    from utilities.constants import BIOMED_CLASSES, CT_SITES
    from inference_utils.inference import interactive_infer_image
    from inference_utils.processing_utils import read_dicom, read_nifti_inplane
    from analysis.a02_tumor_segmentation.m_post_processing import remove_inconsistent_objects

    # Build model config
    opt = load_opt_from_config_files([os.path.join(relative_path, "configs/radiology_segmentation/biomedparse_inference.yaml")])
    opt = init_distributed(opt)

    # Load model from pretrained weights
    if seg_obj == 'tumor':
        opt['LoRA'] = True
        pretrained_pth = os.path.join(CHECKPOINT_DIR, 'BiomedParse', 'PanCancer_LoRA_v1')
    else:
        opt['LoRA'] = False
        pretrained_pth = os.path.join(CHECKPOINT_DIR, 'BiomedParse', 'biomedparse_v1.pt')
    # pretrained_pth = os.path.join(CHECKPOINT_DIR, 'Bayes_BiomedParse', 'Bayes_PanCancer', 'model_state_dict.pt')

    if device == 'gpu':
        if not opt.get('LoRA', False):
            model = BaseModel(opt, build_model(opt)).from_pretrained(pretrained_pth).eval().cuda()
        else:
            with open(f'{pretrained_pth}/adapter_config.json', 'r') as f:
                config = json.load(f)
            model = get_peft_model(BaseModel(opt, build_model(opt)), LoraConfig(**config)).cuda()
            ckpt = torch.load(os.path.join(pretrained_pth, 'module_training_states.pt'))['module']
            ckpt = {key.replace('module.',''): ckpt[key] for key in ckpt.keys() if 'criterion' not in key}
            model.load_state_dict(ckpt)
            model = model.model.eval()
    else:
        raise ValueError(f'Require gpu, but got {device}')
    
    with torch.no_grad():
        model.model.sem_seg_head.predictor.lang_encoder.get_text_embeddings(BIOMED_CLASSES + ["background"], is_eval=True)

    # PANCIA_PROFILE=1 (environment): time the parts of the forward pass, reported per image in the "Profile" log line.
    # Each part is bracketed by torch.cuda.synchronize(), which slows the run a little: for diagnosis only. Outputs unchanged.
    prof = None
    if os.environ.get('PANCIA_PROFILE'):
        prof = {}

        def _timed(obj, attr, name):
            fn = getattr(obj, attr)

            def wrapper(*a, **k):
                torch.cuda.synchronize(); t = time.time()
                out = fn(*a, **k)
                torch.cuda.synchronize(); prof[name] = prof.get(name, 0.0) + time.time() - t
                return out
            setattr(obj, attr, wrapper)
        seem = model.model
        _timed(seem, 'evaluate_demo', 'model_total')
        _timed(seem.backbone, 'forward', 'backbone')
        _timed(seem.sem_seg_head.pixel_decoder, 'forward_features', 'pixel_decoder')
        _timed(seem.sem_seg_head.predictor.lang_encoder, 'get_text_token_embeddings', 'text_encoder')
        _timed(seem.sem_seg_head.predictor, 'forward', 'transformer_decoder')
        logger.info('PANCIA_PROFILE is set: timing the parts of the BiomedParse forward pass')

    if isinstance(format, str): format = [format] * len(img_paths)
    if isinstance(modality, str): modality = [modality] * len(img_paths)
    if isinstance(site, str): site = [site] * len(img_paths)

    unreadable = []
    for idx, (img_path, text_prompt) in enumerate(zip(img_paths, text_prompts)):
        logger.info("Segmenting image: {}/{}: {}".format(idx + 1, len(img_paths), img_path))

        if isinstance(img_path, list):
            img_name = pathlib.Path(img_path[0]).name.replace("_0000.nii.gz", "")
        else:
            img_name = _image_name(img_path, dataset)
        save_mask_path = pathlib.Path(f"{save_dir}/{img_name}_{seg_obj}.nii.gz")
        if save_mask_path.exists() and skip_exist:
            logger.info(f"{save_mask_path.name} has existed, skip!")
            continue

        # read slices from dicom or nifti
        t_start = time.time()
        is_CT = modality[idx] == 'CT'
        ct_site = CT_SITES[site[idx]]
        if format[idx] == 'dicom':
            dicom_dir = pathlib.Path(img_path)
            assert pathlib.Path(img_path).is_dir()
            dicom_paths = sorted(dicom_dir.glob('*.dcm'))
            images = [read_dicom(p, is_CT, ct_site, keep_size=True, return_spacing=True) for p in dicom_paths]
            slice_axis, affine = 0, np.eye(4)
        elif format[idx] == 'nifti':
            # 6 Dec 2026: a damaged or incomplete file (e.g. an interrupted copy) is reported and skipped instead of
            # stopping the whole run; it has no output, so a later run with --skip_exist tries it again
            try:
                images, slice_axis, affine = read_nifti_inplane(img_path, is_CT, ct_site, keep_size=True, return_spacing=True)
            except (OSError, EOFError, zlib.error) as exc:
                logger.error("UNREADABLE image, skipped: %s (%s)", img_path, str(exc).strip().splitlines()[0])
                unreadable.append(str(img_path))
                continue
        else:
            raise ValueError(f'Only support DICOM or NIFTI, but got {format[idx]}')

        t_read = time.time()
        if prof is not None: prof.clear()
        mask_3d = []
        image_4d = []
        prob_3d = []
        feat_4d = []
        meta_data = {} if meta_list is None else meta_list[idx]
        for i, element in enumerate(images):
            assert len(element) == 3
            img, spacing, phase = element

            # use prompt ensemble
            if prompt_ensemble:
                assert isinstance(meta_data, dict)
                meta_data['view'] = phase
                meta_data['slice_index'] = f'{i:03}'
                meta_data['modality'] = modality[idx]
                meta_data['site'] = site[idx]
                meta_data['target'] = text_prompt
                if len(spacing) == 2:
                    meta_data['pixel_spacing'] = spacing
                else:
                    assert len(spacing) == 3
                    pixel_index = list(set([0, 1, 2]) - {slice_axis})
                    pixel_spacing = [spacing[i] for i in pixel_index]
                    meta_data['pixel_spacing'] = pixel_spacing
                prompts = create_prompts(meta_data)
                # prompts = [prompts[2], prompts[9]]
                prompts = [prompts[2]]
            else:
                prompts = [text_prompt]
            # print(f"Segmenting slice [{i+1}/{len(images)}] ...")

            # resize_mask=False would keep mask size to be (1024, 1024)
            ensemble_prob = []
            ensemble_feat = []
            for prompt in prompts:
                if save_radiomics:
                    pred_prob, feature = interactive_infer_image(model, Image.fromarray(img), prompt, resize_mask=True, return_feature=True)
                    ensemble_feat.append(np.transpose(feature, (1, 2, 0)))
                else:
                    pred_prob = interactive_infer_image(model, Image.fromarray(img), prompt, resize_mask=True, return_feature=False)
                ensemble_prob.append(pred_prob)
            pred_prob = np.max(np.concatenate(ensemble_prob, axis=0), axis=0, keepdims=True)
            if beta_params is not None:
                image_4d.append(img)
                prob_3d.append(pred_prob)
            pred_mask = (1*(pred_prob > 0.5)).astype(np.uint8)

            if zoom_in:
                ys, xs = np.where(np.squeeze(pred_mask) == 1)
                min_size = 256
                if len(xs) > 0 and len(ys) > 0:
                    x_min, x_max = np.min(xs), np.max(xs)
                    y_min, y_max = np.min(ys), np.max(ys)
                    H, W = img.shape[:2]
                    box_w = x_max - x_min + 1
                    box_h = y_max - y_min + 1
                    pad_w = max(0, min_size - box_w)
                    pad_h = max(0, min_size - box_h)
                    x_min = max(0, x_min - pad_w // 2)
                    x_max = min(W - 1, x_max + (pad_w - pad_w // 2))
                    y_min = max(0, y_min - pad_h // 2)
                    y_max = min(H - 1, y_max + (pad_h - pad_h // 2))
                    zoom_img = img[y_min:y_max+1, x_min:x_max+1]

                    ensemble_prob = []
                    for prompt in prompts:
                        zoom_pred_prob = interactive_infer_image(model, Image.fromarray(zoom_img), prompt, resize_mask=True, return_feature=False)
                        ensemble_prob.append(zoom_pred_prob)
                    zoom_pred_prob = np.max(np.concatenate(ensemble_prob, axis=0), axis=0, keepdims=True)
                    zoom_pred_prob = np.maximum(pred_prob[:, y_min:y_max+1, x_min:x_max+1], zoom_pred_prob)
                    zoom_pred_mask = (1*(zoom_pred_prob > 0.5)).astype(np.uint8)
                    pred_mask[:, y_min:y_max+1, x_min:x_max+1] = zoom_pred_mask
            mask_3d.append(pred_mask)

            if save_radiomics:
                slice_feat = np.mean(np.stack(ensemble_feat, axis=0), axis=0, keepdims=True)
                feat_4d.append(slice_feat)
        
        logger.info("Using BiomedParse prompt: %s", prompts[0])
        t_infer = time.time()

        # post-processing predicted masks
        mask_3d = np.concatenate(mask_3d, axis=0)

        # crop by breast mask if available
        if meta_data.get("breast_coordinates", False):
            coords = meta_data["breast_coordinates"]
            x_min, x_max = coords["x_min"], coords["x_max"]
            y_min, y_max = coords["y_min"], coords["y_max"]
            z_min, z_max = coords["z_min"], coords["z_max"]

            mask_nib = np.moveaxis(mask_3d, 0, slice_axis) # to nib array
            mask_sitk = np.transpose(mask_nib, (2, 1, 0)) # to sitk array
            mask_new = np.zeros_like(mask_sitk)
            mask_new[x_min:x_max, y_min:y_max, z_min:z_max] = mask_sitk[x_min:x_max, y_min:y_max, z_min:z_max] 
            mask_nib = np.transpose(mask_new, (2, 1, 0)) # to nib array
            mask_3d = np.moveaxis(mask_nib, slice_axis, 0)

        if save_radiomics: feat_4d = np.concatenate(feat_4d, axis=0)
        # keep_largest = seg_obj == 'tumor'
        if beta_params is not None:
            prob_3d = np.concatenate(prob_3d, axis=0)
            image_4d = np.stack(image_4d, axis=0)
            logger.info("Post-processing by removing both unconfident predictions and spatially inconsistent objects")
            mask_3d = remove_inconsistent_objects(mask_3d, prob_3d=prob_3d, image_4d=image_4d, beta_params=beta_params, keep_largest=False)
        else:
            logger.info("Post-processing by removing spatially inconsistent objects")
            if format[idx] == 'dicom':
                voxel_spacing = None
            else:
                voxel_spacing = spacing.tolist()
                z_spacing = voxel_spacing.pop(slice_axis)
                voxel_spacing.insert(0, z_spacing)
            mask_3d = remove_inconsistent_objects(mask_3d, spacing=voxel_spacing, keep_largest=False)
        final_mask = np.moveaxis(mask_3d, 0, slice_axis)
        t_post = time.time()
        logger.info("Timing: %d slices of %s; read %.1f s, inference %.1f s (%.3f s/slice), post-processing %.1f s",
                    len(images), 'x'.join(str(v) for v in images[0][0].shape[:2]), t_read - t_start, t_infer - t_read,
                    (t_infer - t_read) / max(len(images), 1), t_post - t_infer)
        if prof:
            n_sl = max(len(images), 1)
            parts = ['backbone', 'pixel_decoder', 'text_encoder', 'transformer_decoder']
            inside = sum(prof.get(k, 0.0) for k in parts)
            logger.info("Profile (ms/slice): " + ", ".join(f"{k} {1000 * prof.get(k, 0.0) / n_sl:.0f}" for k in parts)
                        + f", rest of model {1000 * (prof.get('model_total', 0.0) - inside) / n_sl:.0f}"
                        + f", outside model (resize, transfer, mask) {1000 * ((t_infer - t_read) - prof.get('model_total', 0.0)) / n_sl:.0f}")
        logger.info(f"Saving predicted segmentation to {save_mask_path}")
        nifti_img = nib.Nifti1Image(final_mask, affine)
        os.makedirs(os.path.dirname(save_mask_path), exist_ok=True)
        nib.save(nifti_img, save_mask_path)
        if save_radiomics:
            radiomic_feat = np.moveaxis(feat_4d, 0, slice_axis)
            ndim = np.squeeze(radiomic_feat).ndim
            if ndim == 3:
                radiomic_feat = np.squeeze(radiomic_feat) * final_mask
                save_feat_path = f"{save_dir}/{img_name}_radiomics.nii.gz"
                nifti_img = nib.Nifti1Image(radiomic_feat, affine)
                logger.info(f"Saving radiomic features to {save_feat_path}")
                nib.save(nifti_img, save_feat_path)
            else:
                radiomic_feat = radiomic_feat[final_mask > 0]
                save_feat_path = f"{save_dir}/{img_name}_radiomics.npy"
                logger.info(f"Saving radiomic features to {save_feat_path}")
                np.save(save_feat_path, radiomic_feat)

    if unreadable:
        logger.error("%d UNREADABLE images were skipped (damaged or incomplete files):\n  %s", len(unreadable), "\n  ".join(unreadable))
    return


def load_beta_params(modality, site, target):
    import json

    beta_path = os.path.join(relative_path, 'analysis/tumor_segmentation/Beta_params.json')
    with open(beta_path, 'r') as f:
        data = json.load(f)
        beta_params = data[f"{modality}-{site}"][target]

    return beta_params


def extract_VoxTell_segmentation(
        dataset,
        seg_obj,
        img_paths,
        save_dir,
        text_prompts=None,
        prompt_batch=0,
        format='nifti',
        site='kidney',
        keep_largest=False,
        prompt_ensemble=False,
        device=None,
        skip_exist=False,
    ):
    """Segment NIfTI volumes with VoxTell v1.1 using free-text prompts.

    The model is read from ``<CHECKPOINT_DIR>/VoxTell/voxtell_v1.1`` (``--checkpoint_dir``)
    directory. The checkpoint is downloaded there only when the required model
    files are missing.
    """

    plan_mode = text_prompts is not None and any(isinstance(t, dict) for t in text_prompts)

    # VoxTell is installed in a separate environment. Keep every backend-specific
    # import local so BiomedParse can run without VoxTell (and vice versa).
    import torch
    from huggingface_hub import snapshot_download
    from nnunetv2.imageio.nibabel_reader_writer import NibabelIOWithReorient
    from voxtell.inference.predictor import VoxTellPredictor
    from analysis.a02_tumor_segmentation.m_post_processing import keep_largest_components

    if prompt_ensemble:
        raise ValueError("prompt_ensemble is currently supported only by BiomedParse")

    model_root = pathlib.Path(CHECKPOINT_DIR, "VoxTell").expanduser().resolve()
    model_dir = model_root / "voxtell_v1.1"
    required_files = (
        model_dir / "plans.json",
        model_dir / "fold_0" / "checkpoint_final.pth",
    )

    if all(path.is_file() for path in required_files):
        logger.info("Using existing VoxTell v1.1 model at %s", model_dir)
    else:
        logger.info("Downloading VoxTell v1.1 model to %s", model_root)
        model_root.mkdir(parents=True, exist_ok=True)
        snapshot_download(
            repo_id="mrokuss/VoxTell",
            allow_patterns="voxtell_v1.1/*",
            local_dir=str(model_root),
        )
        missing = [str(path) for path in required_files if not path.is_file()]
        if missing:
            raise RuntimeError(
                "VoxTell v1.1 download completed without required files: "
                + ", ".join(missing)
            )

    if device is None:
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
    torch_device = torch.device(device)
    predictor = VoxTellPredictor(model_dir=str(model_dir), device=torch_device)
    reader_writer = NibabelIOWithReorient()

    if isinstance(format, str):
        format = [format] * len(img_paths)
    if isinstance(site, str):
        site = [site] * len(img_paths)

    save_dir = pathlib.Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    unreadable = []       # damaged or incomplete files are reported and skipped, not fatal (6 Dec 2026)
    for idx, img_path in enumerate(img_paths):
        logger.info("Segmenting image: %s/%s: %s", idx + 1, len(img_paths), img_path)
        if format[idx] != "nifti":
            raise ValueError("VoxTell currently supports only NIfTI input")
        if isinstance(img_path, list):
            if len(img_path) != 1:
                raise ValueError(
                    "VoxTell currently supports one NIfTI volume per case, not multi-phase input"
                )
            img_path = img_path[0]

        img_name = _image_name(img_path, dataset)

        if plan_mode and isinstance(text_prompts[idx], dict):
            if _voxtell_plan_segment(predictor, reader_writer, img_path, img_name, text_prompts[idx], save_dir,
                                     prompt_batch=prompt_batch, skip_exist=skip_exist) == 'unreadable':
                unreadable.append(str(img_path))
            continue

        save_mask_path = save_dir / f"{img_name}_{seg_obj}.nii.gz"
        if save_mask_path.exists() and skip_exist:
            logger.info("%s has existed, skip!", save_mask_path.name)
            continue
        problem = _nifti_problem(img_path)
        if problem:
            logger.error("UNREADABLE image, skipped: %s (%s)", img_path, problem)
            unreadable.append(str(img_path))
            continue

        if seg_obj == "tumor":
            text_prompt = f"{site[idx]} {seg_obj}"
        else:
            text_prompt = f"{site[idx]}"
        logger.info("Using VoxTell prompt: %s", text_prompt)
        image, properties = reader_writer.read_images([str(img_path)])
        prediction = predictor.predict_single_image(image, [text_prompt])
        mask = np.asarray(prediction[0], dtype=np.uint8)
        if keep_largest:
            mask = keep_largest_components(mask)

        logger.info("Saving predicted segmentation to %s", save_mask_path)
        os.makedirs(os.path.dirname(save_mask_path), exist_ok=True)
        reader_writer.write_seg(mask, str(save_mask_path), properties)

    if unreadable:
        logger.error("%d UNREADABLE images were skipped (damaged or incomplete files):\n  %s", len(unreadable), "\n  ".join(unreadable))
    return

def _plan_prompt_list(plan):
    """Unique VoxTell prompts of one plan -> [dict(text, file, jobs, planner fields)].

    Each job gives its main phrase as '<name>.nii.gz'; alias-ensemble jobs (gate.ensemble) and tier-1 completion jobs also
    give their aliases as '<name>_a2/_a3.nii.gz'. A phrase repeated across jobs is prompted once."""
    entries, by_text = [], {}
    for job in plan['jobs']:
        gate = job.get('gate') or {}
        n_terms = 3 if (gate.get('ensemble') or job.get('tier') == 1) else 1
        for k, text in enumerate(job.get('terms', [])[:n_terms]):
            key = text.strip().lower()
            if key in by_text:
                by_text[key]['jobs'].append(job['plan_index'])
                continue
            fname = job['name'] + ('' if k == 0 else f'_a{k + 1}')
            if any(e['file'] == fname + '.nii.gz' for e in entries):
                fname += f"_j{job['plan_index']}"
            e = dict(text=text, file=fname + '.nii.gz', jobs=[job['plan_index']], entity=job['entity'], side=job.get('side'),
                     list=job.get('list'), tier=job.get('tier'), seg_obj=job['seg_obj'], term_rank=k + 1,
                     host_class=gate.get('host_class'), host_prior=gate.get('host_prior'), gate=gate,
                     relation=job.get('relation'), from_anchor=job.get('from_anchor'))
            entries.append(e)
            by_text[key] = e
    return entries


def _voxtell_plan_segment(predictor, reader_writer, img_path, img_name, plan, save_dir, prompt_batch=0, skip_exist=False):
    """One VoxTell pass with all planned prompts of a scan.

    Writes <save_dir>/<img_name>_plan/<entity>[_<side>]_<tumor|organ>[_a2|_a3].nii.gz (one binary mask per prompt, no
    gating) and <save_dir>/<img_name>_plan_manifest.json. VoxTell batches only the text embedding; its sliding window keeps
    logits for every prompt of the call, so prompt_batch=0 (all prompts in one call) is halved on CUDA out-of-memory."""
    import hashlib, json, time
    import torch
    t0 = time.time()
    entries = _plan_prompt_list(plan)
    out_dir = pathlib.Path(save_dir) / f"{img_name}_plan"
    manifest_path = pathlib.Path(save_dir) / f"{img_name}_plan_manifest.json"
    with open(plan['plan'], 'rb') as f:
        plan_sha1 = hashlib.sha1(f.read()).hexdigest()[:16]

    done = {}
    if skip_exist and manifest_path.exists():
        m = json.load(open(manifest_path))
        if m.get('plan_sha1') == plan_sha1:
            done = {e['file']: e for e in m['masks'] if e.get('status') == 'done' and (out_dir / e['file']).exists()}
    todo = [e for e in entries if e['file'] not in done]
    if not todo:
        logger.info("%s: all %d planned masks exist, skip!", img_name, len(entries))
        return

    problem = _nifti_problem(img_path)
    if problem:
        logger.error("UNREADABLE image, skipped: %s (%s)", img_path, problem)
        return 'unreadable'
    image, properties = reader_writer.read_images([str(img_path)])
    texts = [e['text'] for e in todo]
    vox_ml = float(np.prod(properties['spacing'])) / 1000.0
    out_dir.mkdir(parents=True, exist_ok=True)
    step = len(todo) if prompt_batch <= 0 else min(prompt_batch, len(todo))
    start, n_calls = 0, 0
    while start < len(todo):
        stop = min(start + step, len(todo))
        try:
            prediction = predictor.predict_single_image(image, texts[start:stop])
        except RuntimeError as err:
            if 'out of memory' not in str(err).lower() or step == 1:
                raise
            torch.cuda.empty_cache()
            step = max(1, step // 2)
            logger.warning("%s: out of memory, retrying with %d prompts per call", img_name, step)
            continue
        n_calls += 1
        for k, e in enumerate(todo[start:stop]):
            mask = np.asarray(prediction[k], dtype=np.uint8)
            reader_writer.write_seg(mask, str(out_dir / e['file']), properties)
            done[e['file']] = dict(e, status='done', voxels=int(mask.sum()), ml=round(float(mask.sum()) * vox_ml, 3))
        start = stop

    manifest = dict(image=str(img_path), img_name=img_name, plan=plan['plan'], plan_sha1=plan_sha1, kb_version=plan.get('kb_version'),
                    model='VoxTell v1.1', n_prompts=len(entries), n_calls=n_calls, prompts_per_call=step,
                    seconds=round(time.time() - t0, 1), masks=[done[e['file']] for e in entries])
    with open(manifest_path, 'w') as f:
        json.dump(manifest, f, indent=1, default=str)
    logger.info("%s: %d masks, %d call(s), %.1f s", img_name, len(entries), n_calls, time.time() - t0)


def nni_prompt_key(img_name):
    """prompt file stem of one image: the output stem with '/' replaced by '__' (R2Seg: '<collection>__<stem>')."""
    return img_name.replace('/', '__')


def extract_nnInteractive_segmentation(
        dataset,
        img_paths,
        save_dir,
        prompts_dir,
        variants=('P1', 'P2', 'P3', 'P4'),
        device=None,
        skip_exist=False,
    ):
    """Interactive agent (nnInteractive, 22 Nov 2026; knowledge_base/scripts/interactive/s3_prompts.py, claude/interactive_pilot_2026-11-22.md).

    Prompts come from stage 1 only: <prompts_dir>/<key>.json (+ .npz lasso crops), key = image name with '/' -> '__'. Images without a
    prompt file are skipped. Per image: the NIfTI is loaded with nibabel WITHOUT reorientation, as raw float32 intensities (no windowing
    or normalisation, as nnInteractive requires), in the (x, y, z) array order the prompts use, and set once. Per lesion and variant:
    reset_interactions, add the prompts, save the target buffer (uint8, image affine) as <save_dir>/<img_name>_les<k>_<V>.nii.gz.
    Variants: P1 points; P2 + box of xi on its largest slice; P3 + boxes through anchor centres; P4 points + lasso of xi.
    The outline is a CANDIDATE outline only (never detection support). Timing: <save_dir>/timing_<first>_<last>.csv.
    <CHECKPOINT_DIR>/nnInteractive is NNINTERACTIVE_MODEL_DIR (weights from Hugging Face MIC-DKFZ/nnInteractive, CC BY-NC-SA 4.0; downloaded if missing).
    """
    import csv, json, time
    import nibabel as nib
    if prompts_dir is None:
        raise ValueError("nnInteractive needs --nni_prompts_dir (stage-1 prompts from s3_prompts.py)")
    os.environ["NNINTERACTIVE_MODEL_DIR"] = str(pathlib.Path(CHECKPOINT_DIR, "nnInteractive").expanduser().resolve())
    os.makedirs(os.environ["NNINTERACTIVE_MODEL_DIR"], exist_ok=True)
    # nnInteractive lives in its own environment; keep its imports local
    import torch
    from nnInteractive.model_management import ensure_model_available, get_default_model_id
    from nnInteractive.inference.inference_session import nnInteractiveInferenceSession

    if device is None:
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
    session = nnInteractiveInferenceSession(device=torch.device(device), use_torch_compile=False, verbose=False,
                                            torch_n_threads=min(8, os.cpu_count() or 1), do_autozoom=True)
    model_path = ensure_model_available(get_default_model_id())
    session.initialize_from_trained_model_folder(str(model_path))
    logger.info("nnInteractive model %s (licence: %s)", model_path, getattr(session, "license", "n/a"))

    save_dir = pathlib.Path(save_dir); save_dir.mkdir(parents=True, exist_ok=True)
    names = [_image_name(p[0] if isinstance(p, list) else p, dataset) for p in img_paths]
    tf = save_dir / f"timing_{nni_prompt_key(names[0]) if names else 'none'}_{nni_prompt_key(names[-1]) if names else 'none'}.csv"
    new = not tf.exists(); fh = open(tf, "a", buffering=1); tw = csv.writer(fh)
    if new:
        tw.writerow(["image", "lesion", "variant", "seconds", "voxels", "note"])

    for idx, img_path in enumerate(img_paths):
        if isinstance(img_path, list):
            img_path = img_path[0]
        img_name = names[idx]; key = nni_prompt_key(img_name)
        pj = pathlib.Path(prompts_dir) / f"{key}.json"
        if not pj.exists():
            continue
        prm = json.load(open(pj)); crops = np.load(str(pj)[:-5] + ".npz")
        todo = [(les, V) for les in prm["lesions"] for V in variants
                if not (skip_exist and (save_dir / f"{img_name}_les{les['lesion']}_{V}.nii.gz").exists())]
        if not todo:
            logger.info("%s: all nnInteractive outputs exist, skip", img_name); continue
        logger.info("nnInteractive %s/%s: %s (%d lesion-variants)", idx + 1, len(img_paths), img_name, len(todo))
        t0 = time.time()
        img = nib.load(str(img_path)); arr = np.asarray(img.get_fdata(dtype=np.float32))
        session.set_image(arr[None])
        target = torch.zeros(arr.shape, dtype=torch.uint8); session.set_target_buffer(target)
        tw.writerow([img_name, -1, "set_image", round(time.time() - t0, 2), int(arr.size), ""])
        for les, V in todo:
            t1 = time.time(); note = ""
            try:
                session.reset_interactions()
                for p in les["points"]:
                    session.add_point_interaction(tuple(int(x) for x in p), include_interaction=True)
                if V in ("P2", "P3"):
                    session.add_bbox_interaction(les["box_largest"], include_interaction=True)
                if V == "P3":
                    for b in les["boxes_anchor"]:
                        session.add_bbox_interaction(b, include_interaction=True)
                if V == "P4":
                    session.add_lasso_interaction(crops[f"lasso_{les['lesion']}"].astype(np.uint8), include_interaction=True,
                                                  interaction_bbox=les["lasso_bbox"])
                mask = target.cpu().numpy().astype(np.uint8)
            except Exception as ex:          # keep going; the failure is recorded
                mask = np.zeros(arr.shape, np.uint8); note = "error: " + repr(ex)[:200]
                logger.warning("%s lesion %s %s failed: %s", img_name, les["lesion"], V, ex)
            out = save_dir / f"{img_name}_les{les['lesion']}_{V}.nii.gz"; out.parent.mkdir(parents=True, exist_ok=True)
            nib.save(nib.Nifti1Image(mask, img.affine), str(out))
            tw.writerow([img_name, les["lesion"], V, round(time.time() - t1, 2), int(mask.sum()), note])
        logger.info("%s done in %.1fs", img_name, time.time() - t0)
    fh.close()
    return


def extract_TotalSegmentator_segmentation(
        dataset,
        seg_obj,
        img_paths,
        save_dir,
        format='nifti',
        modality='CT',
        site='kidney',
        keep_largest=False,
        prompt_ensemble=False,
        device=None,
        skip_exist=False,
        task=None,
        fast=False,
        extra_tasks=None,
        roi_subset=None,
        nr_threads_resample=4,
        nr_threads_save=4,
        body_seg=False,
    ):
    """Segment anatomy in NIfTI volumes with TotalSegmentator (multi-label, no prompts).

    Mirrors ``extract_VoxTell_segmentation``. TotalSegmentator is installed in its own
    environment, so every backend import stays inside this function.

    Per image the function writes, next to each other in ``save_dir``:
      ``{img_name}_{seg_obj}.nii.gz``          multi-label mask in the input image grid (task ``total``/``total_mr``)
      ``{img_name}_{seg_obj}_labels.json``     label id -> class name for that task
      ``{img_name}_{seg_obj}_structures.csv``  one row per found class: volume_ml, centroid (RAS, mm),
                                               zmin/zmax (mm), touches_boundary — the input the KB planner needs
      ``{img_name}_{seg_obj}_{extra_task}.nii.gz`` for each ``extra_tasks`` entry (e.g. ``body``, ``tissue_types``)

    Args:
        (weights: ``<CHECKPOINT_DIR>/TotalSegmentator/nnunet/results/...`` from ``--checkpoint_dir``; weights missing for the
            requested task are downloaded there on first use; pre-download on a login node with
            ``TOTALSEG_HOME_DIR=<checkpoint_dir>/TotalSegmentator totalseg_download_weights -t total``).
        task: TotalSegmentator task. ``None`` picks ``total`` for CT and ``total_mr`` for MR per image.
        fast: use the 3 mm low-resolution model (``--fast``); much quicker, coarser masks.
        extra_tasks: optional list of additional TS tasks run on the same image (``body``, ``lung_vessels``,
            ``tissue_types`` [licensed], ``abdominal_muscles`` [licensed], ...).
        device: ``gpu``, ``gpu:N``, ``cuda:N``, ``cpu`` or ``mps`` (default: auto).
        roi_subset: optional list of TS class names; TS then runs only the sub-models covering them
            (big speed-up when a handful of anchors is enough).
        nr_threads_resample / nr_threads_save: CPU threads for TS resampling and saving (TS defaults 1 / 6).
        body_seg: crop to the body region first (faster on scans with a lot of air / table).

    Speed notes: ``total`` = 5 nnU-Net models at 1.5 mm plus CPU resampling, so ~1 min/scan on a GPU is
    normal; ``fast=True`` (3 mm, one model) is ~5-10x quicker; ``roi_subset`` skips unneeded sub-models.
    """
    import json
    import csv
    import nibabel as nib

    # Weights location: TotalSegmentator reads TOTALSEG_HOME_DIR (default ~/.totalsegmentator).
    # Set it before importing the package so every download / lookup uses the repo checkpoint folder.
    model_root = pathlib.Path(CHECKPOINT_DIR, "TotalSegmentator").expanduser().resolve()
    model_root.mkdir(parents=True, exist_ok=True)
    os.environ["TOTALSEG_HOME_DIR"] = str(model_root)
    logger.info("TotalSegmentator weights directory: %s", model_root)

    from totalsegmentator.python_api import totalsegmentator
    from totalsegmentator.map_to_binary import class_map

    if prompt_ensemble:
        raise ValueError("prompt_ensemble is not applicable to TotalSegmentator (no text prompts)")
    if seg_obj != "organ":
        logger.warning("TotalSegmentator segments anatomy; seg_obj=%r is unusual (expected 'organ')", seg_obj)
    if keep_largest:
        logger.warning("keep_largest is ignored for TotalSegmentator multi-label output")

    # TotalSegmentator device vocabulary: gpu | gpu:N | cpu | mps
    if device is None:
        try:
            import torch
            ts_device = "gpu" if torch.cuda.is_available() else ("mps" if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available() else "cpu")
        except Exception:
            ts_device = "cpu"
    else:
        ts_device = str(device).replace("cuda", "gpu")
    logger.info("TotalSegmentator device: %s", ts_device)

    if isinstance(format, str):
        format = [format] * len(img_paths)
    if isinstance(modality, str):
        modality = [modality] * len(img_paths)
    if isinstance(site, str):
        site = [site] * len(img_paths)
    extra_tasks = list(extra_tasks or [])

    save_dir = pathlib.Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    def _structure_table(mask_img, label_names):
        """Per-label volume / centroid / z-extent / boundary contact in patient (RAS) coordinates.
        Single pass over the volume: bincount (volumes), find_objects (bboxes), center_of_mass (centroids)."""
        from scipy import ndimage
        data = np.asanyarray(mask_img.dataobj)
        if data.dtype.kind not in "iu":
            data = np.rint(data).astype(np.int32)
        affine = mask_img.affine
        vox_ml = float(abs(np.linalg.det(affine[:3, :3]))) / 1000.0
        counts = np.bincount(data.ravel())
        labels = np.nonzero(counts)[0]
        labels = labels[labels > 0]
        if labels.size == 0:
            return []
        objs = ndimage.find_objects(data)                      # index i -> slices for label i+1 (None if absent)
        coms = ndimage.center_of_mass(np.ones_like(data, dtype=np.uint8), data, labels.tolist())
        shape = np.array(data.shape)
        rows = []
        for lab, com in zip(labels, coms):
            sl = objs[int(lab) - 1]
            if sl is None:
                continue
            mins = np.array([x.start for x in sl]); maxs = np.array([x.stop - 1 for x in sl])
            centroid_ras = affine[:3, :3] @ np.asarray(com, dtype=float) + affine[:3, 3]
            corners = np.array([[x, y, z] for x in (mins[0], maxs[0]) for y in (mins[1], maxs[1]) for z in (mins[2], maxs[2])], dtype=float)
            corners_ras = (affine[:3, :3] @ corners.T).T + affine[:3, 3]
            touches = bool(np.any(mins == 0) or np.any(maxs == shape - 1))
            n = int(counts[lab])
            rows.append(dict(label=int(lab), name=label_names.get(int(lab), str(int(lab))), n_voxels=n,
                             volume_ml=round(n * vox_ml, 3),
                             centroid_x_mm=round(float(centroid_ras[0]), 2), centroid_y_mm=round(float(centroid_ras[1]), 2), centroid_z_mm=round(float(centroid_ras[2]), 2),
                             zmin_mm=round(float(corners_ras[:, 2].min()), 2), zmax_mm=round(float(corners_ras[:, 2].max()), 2),
                             touches_boundary=touches))
        return rows

    unreadable = []       # damaged or incomplete files are reported and skipped, not fatal (6 Dec 2026)
    for idx, img_path in enumerate(img_paths):
        logger.info("Segmenting image: %s/%s: %s", idx + 1, len(img_paths), img_path)
        if format[idx] != "nifti":
            raise ValueError("TotalSegmentator currently supports only NIfTI input")
        if isinstance(img_path, list):
            if len(img_path) != 1:
                raise ValueError("TotalSegmentator supports one NIfTI volume per case, not multi-phase input")
            img_path = img_path[0]

        img_name = _image_name(img_path, dataset)

        save_mask_path = save_dir / f"{img_name}_{seg_obj}.nii.gz"
        labels_path = save_dir / f"{img_name}_{seg_obj}_labels.json"
        table_path = save_dir / f"{img_name}_{seg_obj}_structures.csv"
        if save_mask_path.exists() and table_path.exists() and skip_exist:
            logger.info("%s has existed, skip!", save_mask_path.name)
            continue
        problem = _nifti_problem(img_path)
        if problem:
            logger.error("UNREADABLE image, skipped: %s (%s)", img_path, problem)
            unreadable.append(str(img_path))
            continue

        img_task = task or ("total_mr" if str(modality[idx]).upper().startswith("MR") else "total")
        if img_task not in class_map:
            raise ValueError(f"Unknown TotalSegmentator task {img_task!r}")
        logger.info("Using TotalSegmentator task: %s (fast=%s) for %s", img_task, fast, img_path)
        os.makedirs(os.path.dirname(save_mask_path), exist_ok=True)

        # multi-label output written directly to save_mask_path (ml=True -> single file)
        totalsegmentator(
            str(img_path), str(save_mask_path),
            ml=True, task=img_task, fast=fast, device=ts_device,
            roi_subset=roi_subset, body_seg=body_seg,
            nr_thr_resamp=nr_threads_resample, nr_thr_saving=nr_threads_save,
            quiet=True, verbose=False, skip_saving=False,
        )

        label_names = {int(k): v for k, v in class_map[img_task].items()}
        with open(labels_path, "w") as f:
            json.dump(dict(task=img_task, fast=fast, modality=str(modality[idx]), site=str(site[idx]), labels=label_names), f, indent=1)

        mask_img = nib.load(str(save_mask_path))
        rows = _structure_table(mask_img, label_names)
        with open(table_path, "w", newline="") as f:
            fieldnames = ["label", "name", "n_voxels", "volume_ml", "centroid_x_mm", "centroid_y_mm", "centroid_z_mm", "zmin_mm", "zmax_mm", "touches_boundary"]
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            for r in rows:
                w.writerow(r)
        logger.info("Saved %s (%d structures) and %s", save_mask_path.name, len(rows), table_path.name)

        for extra in extra_tasks:
            if extra not in class_map:
                logger.warning("Skipping unknown extra task %r", extra)
                continue
            extra_path = save_dir / f"{img_name}_{seg_obj}_{extra}.nii.gz"
            if extra_path.exists() and skip_exist:
                continue
            logger.info("Running extra TotalSegmentator task: %s", extra)
            try:
                totalsegmentator(str(img_path), str(extra_path), ml=True, task=extra, fast=fast, device=ts_device,
                                 nr_thr_resamp=nr_threads_resample, nr_thr_saving=nr_threads_save, quiet=True, verbose=False)
            except Exception as exc:  # licensed tasks raise without a licence key
                logger.warning("Extra task %s failed for %s: %s", extra, img_name, exc)

    if unreadable:
        logger.error("%d UNREADABLE images were skipped (damaged or incomplete files):\n  %s", len(unreadable), "\n  ".join(unreadable))
    return

def create_prompts(meta_data):
    keys = ['view', 'slice_index', 'modality', 'site', 'target']
    assert all(meta_data.get(k) is not None for k in keys), f"all basic info {keys} should be provided"
    view = meta_data['view']
    slice_index = meta_data['slice_index']
    modality = meta_data['modality']
    site = meta_data['site']
    target_name = meta_data['target']
    # target = 'tumor' if 'tumor' in target_name else target_name
    # target = "tumor located within fibroglandular tissue of the breast"
    target = "tumor located within the breast, adjacent to the chest wall"

    # basic_prompts = [
    #     f"{target_name} in {site} {modality}",
    #     f"{view} slice {slice_index} showing {target} in {site}",
    #     f"{target} located in the {site} on {modality}",
    #     f"{view} {site} {modality} with {target}",
    #     f"{target} visible in slice {slice_index} of {modality}",
    # ]
    basic_prompts = [
        f"{target_name} in {site} {modality}",
        f"{view} slice {slice_index} showing {target}",
        f"{target} on {modality}",
        f"{view} {modality} with {target}",
        f"{target} visible in slice {slice_index} of {modality}",
    ]

    # meta information
    keys = ['pixel_spacing', 'field_strength', 'bilateral', 'scanner_manufacturer']
    meta_prompts = []
    if all(meta_data.get(k) is not None for k in keys):
        pixel_spacing = meta_data['pixel_spacing']
        x_spacing, y_spacing = pixel_spacing[0], pixel_spacing[1]
        field_strength = meta_data['field_strength']
        bilateral_mri = meta_data['bilateral']
        lateral = 'bilateral' if bilateral_mri == 1 else 'unilateral'
        manufacturer = meta_data['scanner_manufacturer']
        meta_prompts = [
            f"a {modality} scan of the {lateral} {site}, {view} view, slice {slice_index}, pixel spacing {x_spacing:.2f}x{y_spacing:.2f} mm, showing {target}",
            f"{lateral} {site} {modality} in {view} view at slice {slice_index} with spacing {x_spacing:.2f}x{y_spacing:.2f} mm, includes {target}",
            f"{view} slice {slice_index} from a {field_strength}T {manufacturer} {modality} of the {lateral} {site}, pixel spacing {x_spacing:.2f}x{y_spacing:.2f} mm, showing {target}",
            f"{lateral} {site} {modality} in {view} view, slice {slice_index}, using {field_strength}T {manufacturer} scanner, spacing {x_spacing:.2f}x{y_spacing:.2f} mm, showing {target}",
            f"{modality} of the {lateral} {site} at slice {slice_index}, {view} view, spacing: {x_spacing:.2f}x{y_spacing:.2f} mm, scanned by {field_strength}T {manufacturer} scanner, shows {target}"
        ]
    
    return basic_prompts + meta_prompts

if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )
    ## argument parser
    parser = argparse.ArgumentParser()
    parser.add_argument('--radiology', default="/home/s/sg2162/projects/TCIA_NIFTI/image")
    parser.add_argument('--dataset', default="MAMAMIA", type=str)
    parser.add_argument('--seg_obj', default="tumor", choices=["tumor", "organ"], type=str)
    parser.add_argument("--keep_largest", action="store_true")
    parser.add_argument('--phase', default="single", choices=["single", "multiple"], type=str)
    parser.add_argument('--format', default="nifti", choices=["dicom", "nifti"], type=str)
    parser.add_argument('--meta_info', default=None)
    parser.add_argument('--save_dir', default="/home/sg2162/rds/hpc-work/Experiments/radiomics", type=str)
    parser.add_argument('--model', default="BiomedParse", choices=["SegVol", "BiomedParse", "VoxTell", "TotalSegmentator", "nnInteractive"], type=str)
    parser.add_argument('--checkpoint_dir', default=os.path.join(relative_path, 'checkpoints'), type=str,
                        help='Folder holding every model\'s weights as <checkpoint_dir>/<Model>/ (BiomedParse, VoxTell, TotalSegmentator, '
                             'nnInteractive, ...); default: checkpoints/ in the repo; missing VoxTell / TotalSegmentator / nnInteractive '
                             'weights are downloaded there')
    parser.add_argument(
        '--device',
        default=None,
        type=str,
        help='Torch device for VoxTell/TotalSegmentator, e.g. cuda:0 or cpu (default: auto-detect)',
    )
    parser.add_argument(
        '--ts_task',
        default=None,
        type=str,
        help='TotalSegmentator task; default picks total (CT) or total_mr (MR) per image',
    )
    parser.add_argument('--ts_fast', action='store_true', help='TotalSegmentator 3 mm fast model')
    parser.add_argument('--ts_roi_subset', default=None, nargs='*', help='Only these TS classes (runs only the needed sub-models)')
    parser.add_argument('--ts_threads', default=4, type=int, help='CPU threads for TS resampling/saving (match your Slurm --cpus-per-task)')
    parser.add_argument('--ts_body_seg', action='store_true', help='Crop to body region before segmenting')
    parser.add_argument(
        '--ts_extra_tasks',
        default=None,
        nargs='*',
        help='Additional TotalSegmentator tasks run per image, e.g. body lung_vessels tissue_types',
    )
    parser.add_argument('--planner_dir', default=None, type=str,
                        help='Planner output root (…/TCGA_Seg/Planner or …/Planner/Radiology): prompts come from each image\'s *_plan.json')
    parser.add_argument('--plan_lists', default=None, nargs='*', help='Planner lists to run, e.g. T (tumour prompts only) or T A B; default all')
    parser.add_argument('--voxtell_prompt_batch', default=0, type=int,
                        help='Prompts per VoxTell call; 0 = all planned prompts in one call, halved automatically on CUDA out-of-memory')
    parser.add_argument('--r2seg_collections', default=None, nargs='*',
                        help='R2Seg collections to run (default: every collection folder with images/)')
    parser.add_argument('--r2seg_prostate_seq', default='t2', choices=['t2', 'adc', 'both'],
                        help='Prostate_Tumor_00 images to run (T2 and ADC per case)')
    parser.add_argument('--nni_prompts_dir', default=None, type=str,
                        help='nnInteractive: folder of stage-1 prompts (<collection>__<stem>.json/.npz from s3_prompts.py); only images with prompts run')
    parser.add_argument('--nni_variants', default=['P1', 'P2', 'P3', 'P4'], nargs='*', help='nnInteractive prompt variants (pilot: all; at scale: the chosen one)')
    parser.add_argument('--odelia_centres', default=None, nargs='*', help='ODELIA centres to run (default: all, e.g. CAM MHA RSH RUMC UKA UMCU)')
    parser.add_argument('--odelia_sequences', default=None, nargs='*',
                        help='ODELIA sequences to run, e.g. Pre Post_1 T2 (default: every acquired sequence present; derived Sub_* excluded)')
    parser.add_argument('--cancerverse_group', default=None, choices=['tumor', 'normal'],
                        help='CancerVerseMini: run one group of the sampling metadata only (default: both)')
    parser.add_argument('--skip_exist', action='store_true', help='Skip images whose outputs already exist (resume)')
    parser.add_argument('--count_only', action='store_true',
                        help='Print N_IMAGES=<number of images of this dataset / model selection> and exit without loading a model '
                             '(used by assets/scripts/pancia.sh to split the images over processes and jobs)')
    parser.add_argument('--start', default=0, type=int, help='First image index (for sharding)')
    parser.add_argument('--end', default=None, type=int, help='Stop before this image index (default: all)')
    args = parser.parse_args()
    CHECKPOINT_DIR = str(pathlib.Path(args.checkpoint_dir).expanduser().resolve())     # module global, read by every extractor
    logger.info('checkpoints: %s', CHECKPOINT_DIR)

    save_dir = pathlib.Path(args.save_dir) / args.model

    if args.dataset == 'MAMAMIA':
        dataset_info = prepare_MAMAMIA_info(
            img_dir=args.radiology,
            img_format=args.format,
            phase=args.phase,
            meta_info=args.meta_info
        )
    elif args.dataset == 'TCGA':
        dataset_info = prepare_TCGA_radiology_info(
            img_json=args.radiology,
            img_format=args.format,
            seg_obj=args.seg_obj,
            planner_dir=args.planner_dir,
            plan_lists=args.plan_lists,
        )
    elif args.dataset == 'CPTAC':
        dataset_info = prepare_CPTAC_radiology_info(
            img_json=args.radiology,
            img_format=args.format,
            seg_obj=args.seg_obj,
            planner_dir=args.planner_dir,
            plan_lists=args.plan_lists,
        )
    elif args.dataset == 'R2Seg':
        dataset_info = prepare_R2Seg_info(
            r2seg_dir=args.radiology,
            collections=args.r2seg_collections,
            seg_obj=args.seg_obj,
            img_format=args.format,
            prostate_seq=args.r2seg_prostate_seq,
            planner_dir=args.planner_dir,
            plan_lists=args.plan_lists,
        )
    elif args.dataset == 'ODELIA':
        dataset_info = prepare_ODELIA_info(
            odelia_dir=args.radiology,
            centres=args.odelia_centres,
            sequences=args.odelia_sequences,
            seg_obj=args.seg_obj,
            img_format=args.format,
            planner_dir=args.planner_dir,
            plan_lists=args.plan_lists,
        )
    elif args.dataset == 'CancerVerseMini':
        dataset_info = prepare_CancerVerseMini_info(
            cancerverse_dir=args.radiology,
            group=args.cancerverse_group,
            seg_obj=args.seg_obj,
            img_format=args.format,
            planner_dir=args.planner_dir,
            plan_lists=args.plan_lists,
        )
    elif args.dataset == 'MerlinMini':
        dataset_info = prepare_MerlinMini_info(
            merlin_dir=args.radiology,
            seg_obj=args.seg_obj,
            img_format=args.format,
            planner_dir=args.planner_dir,
            plan_lists=args.plan_lists,
        )
    else:
        raise ValueError(f'Dataset {args.dataset} is currently unsupported')

    # extract radiology segmentation
    # warning: do not run this function in a loop
    logger.info(f"starting segmentation on {dataset_info['name']}...")
    if args.model == 'nnInteractive':
        # only images with a stage-1 prompt file; --start/--end then index these images
        if not args.nni_prompts_dir:
            raise ValueError('--model nnInteractive needs --nni_prompts_dir')
        keep = [i for i, p in enumerate(dataset_info['img_paths'])
                if (pathlib.Path(args.nni_prompts_dir) / (nni_prompt_key(_image_name(p[0] if isinstance(p, list) else p, args.dataset)) + '.json')).exists()]
        n0 = len(dataset_info['img_paths'])
        for k in ('img_paths', 'lab_paths', 'plan_paths', 'text_prompts', 'modality', 'site', 'img_format'):
            if isinstance(dataset_info.get(k), list) and len(dataset_info[k]) == n0:
                dataset_info[k] = [dataset_info[k][i] for i in keep]
        logger.info("nnInteractive: %d images with prompts", len(dataset_info['img_paths']))
    if args.count_only:
        print(f"N_IMAGES={len(dataset_info['img_paths'])}")
        sys.exit(0)
    sl = slice(args.start, args.end)
    extract_radiology_segmentation(
        dataset=args.dataset,
        seg_obj=args.seg_obj,
        img_paths=dataset_info['img_paths'][sl],
        text_prompts=dataset_info['text_prompts'][sl],
        model_mode=args.model,
        save_dir=save_dir,
        modality=dataset_info['modality'][sl],
        site=dataset_info['site'][sl],
        meta_list=dataset_info['meta_list'],
        img_format=dataset_info['img_format'][sl],
        beta_params=None,
        keep_largest=args.keep_largest,
        prompt_ensemble=False,
        save_radiomics=False,
        zoom_in=False,
        device=args.device,
        skip_exist=args.skip_exist,
        ts_task=args.ts_task,
        ts_fast=args.ts_fast,
        ts_extra_tasks=args.ts_extra_tasks,
        ts_roi_subset=args.ts_roi_subset,
        ts_threads=args.ts_threads,
        ts_body_seg=args.ts_body_seg,
        voxtell_prompt_batch=args.voxtell_prompt_batch,
        nni_prompts_dir=args.nni_prompts_dir,
        nni_variants=tuple(args.nni_variants),
    )
