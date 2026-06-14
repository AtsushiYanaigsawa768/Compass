# FT-LLM 2026: COMPASS — 日本語 Vision-Language Model ファインチューニングパイプライン

[English / 英語版](README.md)

本プロジェクトは、[FT-LLM 2026 の自由形タスク](https://llm-jp.github.io/tuning-competition/2026/feature.html)の一環として行われました。

**タイトル:** 推論強化と文書読解の統合による日本語金融VLMの開発

この研究は、[栁澤篤](https://atsushiyanaigsawa768.github.io/mysite/ja/)と[柿本源心](https://github.com/kakimoto0225)の2人によって行われました。

## 📄 論文採択情報

本研究は、**ICML 2026 Workshop on Continual Adaptation at Scale: Towards Sustainable AI (CATS) に採択されました**。

**Staged Continual Adaptation of Multimodal Foundation Models for Japanese Financial Documents**
柿本源心、栁澤篤（京都大学）

学習結果や、詳しい研究内容に関しては、以下のブログを参照してください。

- [HuggingFace Collection](https://huggingface.co/collections/Yana/compass)
- [Blog (English)](https://atsushiyanaigsawa768.github.io/mysite/en/blog/compass/)
- [Blog (日本語)](https://atsushiyanaigsawa768.github.io/mysite/ja/blog/compass/)

## VLMアーキテクチャ

```mermaid
graph TD
    A["Input Image"]
    B["Input Text"]
    A --> C["SigLIP-v2 Vision Encoder"]
    C --> D["MLP Projector"]
    D --> E["LLM-JP-4-8B-Instruct Large Language Model"]
    B --> E
    E --> F["Output Text"]
```

| コンポーネント | モデル | パラメータ |
|--------------|-------|----------|
| Vision Encoder | `google/siglip2-so400m-patch14-384` | Stage 1-1凍結、Stage 1-2学習可能 |
| MLP Projector | Linear(1152→4096) → GELU → Linear(4096→4096) | ~8M, 学習可能 |
| LLM | LLM-JP-4-8B-Instruction-model | 8B |

## パイプライン

実行順序は数値順に従います:

```
phase1 (VLM事前学習)
  ├── Stage 1-1: 画像キャプション事前学習（Projectorのみ学習）
  └── Stage 1-2: 視覚指示チューニング（Projector + LLM学習）
        └─→ phase2 (LLMファインチューニング)
              ├── SFT: Qwen3-30Bからの知識蒸留
              └── DPO: Direct Preference Optimization
                    └─→ phase3 (ドメインファインチューニング)
                          ├── TAT-QA / ConvFinQA / FinQA
                          └── ドメイン固有QA
                                └─→ eval (評価)
                                      ├── GSM8K (数学)
                                      ├── JP Harness (金融MCQ)
                                      └── EDINET Bench (分類)
```

> **注意:** スクレイピングおよびデータ生成スクリプト（`scraping/`、`data-prepare/`）にはPythonの構文上の問題が存在する可能性があります。これらのスクリプトは参考として提供されています。

## ディレクトリ構成

| ディレクトリ | フェーズ | 目的 |
|------------|---------|------|
| `scraping/` | データ収集 | 日本の政府系サイト（内閣府、金融庁、財務省）からのPDFスクレイピング |
| `data-prepare/` | データ準備 | QAペア生成、ドメイン固有の金融QA |
| `phase1/` | VLM事前学習 | Stage 1-1 キャプション事前学習 + Stage 1-2 指示チューニング |
| `phase2/` | LLMファインチューニング | SFT（教師あり微調整）+ DPO（選好最適化） |
| `phase3/` | ドメインファインチューニング | 金融QA（TAT-QA, ConvFinQA, FinQA）+ ドメイン固有QA |
| `eval/` | 評価 | GSM8K, JP Harness (5タスク), EDINET Bench (3タスク) |

## 主要データセット

### 学習データセット

| データセット | フェーズ | ソース |
|------------|---------|--------|
| STAIR Captions (~330k, license_id=4) | Phase 1 Stage 1-1 | [shunk031/STAIR-Captions](https://huggingface.co/datasets/shunk031/STAIR-Captions) |
| OCR Dataset | Phase 1 Stage 1-1 | [Yana/ft-llm-2026-ocr-dataset](https://huggingface.co/datasets/Yana/ft-llm-2026-ocr-dataset) |
| QA Dataset | Phase 1 Stage 1-2 | [Yana/ft-llm-2026-qa-dataset](https://huggingface.co/datasets/Yana/ft-llm-2026-qa-dataset) |
| ja-vg-vqa-conversation (~90k) | Phase 1 Stage 1-2 | [llm-jp/ja-vg-vqa-conversation](https://huggingface.co/datasets/llm-jp/ja-vg-vqa-conversation) |
| SFT Reasoning Dataset | Phase 2 SFT | [Yana/ft-llm-2026-reasoning-sft](https://huggingface.co/datasets/Yana/ft-llm-2026-reasoning-sft) |
| DPO Reasoning Dataset | Phase 2 DPO | [Yana/ft-llm-2026-reasoning-dpo](https://huggingface.co/datasets/Yana/ft-llm-2026-reasoning-dpo) |
| Domain-specific QA | Phase 3 | [Yana/ft-llm-2026-domain-specific-qa](https://huggingface.co/datasets/Yana/ft-llm-2026-domain-specific-qa) |
| TAT-QA, ConvFinQA, FinQA | Phase 3 | [phase3/README.md](phase3/README.md) 参照 |

### 評価ベンチマーク

| ベンチマーク | タイプ | 言語 | ドメイン |
|------------|--------|------|---------|
| GSM8K | 数学推論 | 英語 | 一般 |
| JP Harness (5タスク) | 多肢選択 | 日本語 | 金融 |
| EDINET Bench (3タスク) | 分類 | 日本語 | 金融 |

## クイックスタート

### 環境構築

- Python 3.10以上
- CUDA 12.1以上
- NVIDIA GPU 1枚以上（フルパイプラインにはH100 80GB推奨）

```bash
python -m venv venv
source venv/bin/activate    # Linux/Mac
venv\Scripts\activate       # Windows
pip install -r phase1/requirements.txt       # VLM事前学習
pip install -r phase3/requirements.txt       # ドメインファインチューニング
```

### パイプラインの実行 (Model B)

```bash
# 環境変数の設定
export LLM_PATH="/path/to/llm-jp-4-8b-instruct"
export VG_IMAGE_DIR="/path/to/visual_genome"
export HF_TOKEN="hf_xxxxx"

# Phase 1 Stage 1-1: キャプション + OCR事前学習（Projectorのみ）
python phase1/train_stage1_1.py \
    --llm_path $LLM_PATH \
    --vision_tower google/siglip2-so400m-patch14-384 \
    --no_anyres \
    --output_dir ./outputs/modelB/phase1/stage1-1 \
    --ocr_mode huggingface \
    --batch_size 2 \
    --gradient_accumulation_steps 64 \
    --epochs 2 \
    --learning_rate 1e-3 \
    --warmup_ratio 0.03 \
    --max_seq_length 2048 \
    --mixed_precision bf16 \
    --save_steps 500 \
    --logging_steps 10

# Phase 1 Stage 1-2: インストラクション + QAチューニング（VE + Projector + LLM）
python phase1/train_stage1_2.py \
    --llm_path ./outputs/modelB/phase1/stage1-1/checkpoint-best \
    --base_llm_path $LLM_PATH \
    --vision_tower google/siglip2-so400m-patch14-384 \
    --use_anyres \
    --vision_lr 2e-6 \
    --output_dir ./outputs/modelB/phase1/stage1-2 \
    --use_huggingface \
    --image_dir $VG_IMAGE_DIR \
    --batch_size 2 \
    --gradient_accumulation_steps 128 \
    --epochs 1 \
    --learning_rate 1e-5 \
    --warmup_ratio 0.03 \
    --max_seq_length 2048 \
    --mixed_precision bf16 \
    --use_lora \
    --lora_r 64 \
    --lora_alpha 128 \
    --save_steps 500 \
    --logging_steps 10

# LoRAマージ（Phase 1）
python phase2/merge_adapter.py \
    --base_model $LLM_PATH \
    --adapter_path ./outputs/modelB/phase1/stage1-2/checkpoint-best \
    --output_dir ./outputs/modelB/phase1/merged_llm \
    --torch_dtype bfloat16

cp ./outputs/modelB/phase1/stage1-2/checkpoint-best/mm_projector.bin \
   ./outputs/modelB/phase1/merged_llm/

# Phase 2 SFT
python phase2/SFT/train_sft.py \
    --base_model ./outputs/modelB/phase1/merged_llm \
    --hf_dataset Yana/ft-llm-2026-reasoning-sft \
    --output_dir ./outputs/modelB/phase2/SFT \
    --dataset_fraction 1.0 \
    --learning_rate 2e-4 \
    --global_batch_size 64 \
    --micro_batch_size 2 \
    --num_epochs 1 \
    --lora_r 32 \
    --lora_alpha 64 \
    --max_seq_length 2048 \
    --num_gpus 1 \
    --gradient_checkpointing \
    --warmup_ratio 0.03 \
    --save_steps 500

# Phase 2 マージ
python phase2/merge_adapter.py \
    --base_model ./outputs/modelB/phase1/merged_llm \
    --adapter_path ./outputs/modelB/phase2/SFT \
    --output_dir ./outputs/modelB/phase2/merged \
    --torch_dtype bfloat16

# Phase 3: ドメインファインチューニング（例: ConvFinQA）
python phase3/download_datasets.py --output_dir ./datasets --datasets all

python phase3/train_convfinqa.py \
    --llm_path ./outputs/modelB/phase2/merged \
    --data_path ./datasets/ConvFinQA/data.zip \
    --output_dir ./outputs/modelB/phase3/convfinqa \
    --data_format turn \
    --batch_size 2 \
    --gradient_accumulation_steps 8 \
    --epochs 3 \
    --learning_rate 5e-6 \
    --max_seq_length 2048 \
    --mixed_precision bf16 \
    --use_lora \
    --lora_r 16 \
    --lora_alpha 32 \
    --save_steps 500 \
    --logging_steps 10

# 評価
python eval/gsm8k/eval_gsm8k.py \
    --model_path ./outputs/modelB/phase2/merged \
    --output_dir ./eval_results/gsm8k \
    --n_shots 8 \
    --torch_dtype bf16
```

## ドキュメント

- [Phase 1: VLM事前学習](phase1/README.md)
- [Phase 2: LLMファインチューニング](phase2/README.md)
- [Phase 3: ドメインファインチューニング](phase3/README.md)
- [評価](eval/README.md)
- [VLM Build Guide（全パイプライン詳細）](VLM_BUILD_GUIDE.md)

## 注意事項

- **チェックポイント/レジューム**: 全パイプラインはチェックポイントベースのレジュームをサポートしています。同じコマンドを再実行すると自動的に最後のチェックポイントから再開されます。
- **データセットキャッシュ**: 学習スクリプトはトークン化されたデータを`.pkl`ファイルとしてキャッシュします。データセットが変更された場合はキャッシュファイルを削除してください。
- **スクレイピング**: スクレイピングスクリプトには遅延（0.5-1.0秒）が組み込まれています。サーバー過負荷を避けるため削減しないでください。これらのスクリプトには構文上の問題がある可能性があります。
- **開発環境**: `python3`ではなく`python`をプライマリコマンドとして使用します（Windows開発環境）。

## 貢献

研究全体の方向性は2人で決定しました。柿本源心が Phase 2 のデータセット作成とファインチューニングを担当し、栁澤篤がそれ以外のすべての実験（Phase 1・3 のデータセット作成とファインチューニング）を行い、評価、論文執筆を主導しました。

## ライセンス

MIT License
