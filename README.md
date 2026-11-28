# PAG-Diff

PAG-Diff generates a postoperative X-ray and a corresponding contour overlay from a preoperative X-ray, its contour, and a surgical plan. This review release includes the final fine-tuning stage and inference code.

## Installation

Run from the repository root with Python 3.10. The default commands use one CUDA GPU with BF16 support for training and FP16 for inference.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Inputs

Supply the dataset and model weights locally. The loaders read one JSON object per case from `manifests/<split>.jsonl`. Image paths are relative to the dataset root. A training record has the following form on a single line.

```json
{"case_id":"001","original_image":"001/pre.png","original_image_contour":"001/pre_mask.png","edited_image":"001/post.png","edited_image_contour":"001/post_mask.png","canonical_surgical_prompt_v03":"Example surgical plan","scheme_tags_v03":["example_tag"]}
```

Contour masks use white foreground on black. Use plan tags from the vocabulary saved in the checkpoint’s `plan_adapter/config.json`. Inference reads only the preoperative inputs and the plan.

## Training

Start from a checkpoint with a complete InstructPix2Pix `pipeline/`, `extension_config.json`, and trained `jca/` (region-query scale 0.5) and `plan_adapter/` directories. The script freezes the plan adapter and fine-tunes JCA and the UNet decoder side with contour loss.

```bash
bash scripts/train.sh /path/to/dataset /path/to/source_checkpoint --eval_split valid
```

This example trains on `train.jsonl` and uses eight cases from `valid.jsonl` for checkpoint selection every 1,000 updates. The original experiment launcher used `test.jsonl` for this selection, which is the script default. The final model is written to `outputs/train/final/` and the best evaluated checkpoint to `outputs/train/best_contour/`.

## Inference

```bash
bash scripts/infer.sh /path/to/dataset outputs/train/final
```

The script reads `manifests/test.jsonl` and writes postoperative predictions (`*_pred.png`), JCA diagnostics, and `metadata.jsonl` to `outputs/predictions/`. Append `--save-stream2` to save the generated contour overlay, or `--num_samples 1` to run a single case.
