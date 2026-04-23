# Image Network

画像を CLIP の特徴量で比較し、視覚的類似度を2次元マップとして可視化するツールです。
似た画像が近くに集まり、クラスタごとに CLIP のゼロショット分類でラベルが付きます。

## 機能

- **画像マッピング**: CLIP (ViT-L/14) で特徴抽出 → UMAP で2次元に圧縮
- **クラスタリング**: UMAP 座標上で K-means、各クラスタを CLIP テキスト類似度で自動ラベリング
- **個別分類**: 各画像に CLIP ゼロショット分類で上位3ラベル＋確信度を表示
- **インタラクティブ**: ズーム・パン対応、ホバーでラベル表示

## 技術スタック

| | 技術 |
|---|---|
| 特徴抽出 | [CLIP ViT-L/14](https://huggingface.co/openai/clip-vit-large-patch14) (HuggingFace Transformers) |
| 次元削減 | [UMAP](https://umap-learn.readthedocs.io/) |
| クラスタリング | K-means (scikit-learn) |
| バックエンド | FastAPI + Python |
| フロントエンド | React + Vite |
| 可視化 | react-zoom-pan-pinch |

## ローカルセットアップ

### 必要環境

- Python 3.10–3.12
- Node.js 18+
- （推奨）NVIDIA GPU + CUDA 12.x

### バックエンド

```bash
cd backend
python -m venv .venv
# Windows
.venv\Scripts\activate
# Mac/Linux
source .venv/bin/activate

pip install -r requirements.txt

# NVIDIA GPU がある場合（CUDA バージョンに合わせて変更）
pip install torch --index-url https://download.pytorch.org/whl/cu126
```

```bash
uvicorn main:app --reload
```

初回起動時に CLIP モデル（約900MB）を自動ダウンロードします。

### フロントエンド

```bash
cd frontend
npm install
npm run dev
```

ブラウザで http://localhost:5173 を開きます。

## 使い方

1. **「+ 画像を追加」** からサイドパネルを開く
2. 画像をドラッグ&ドロップ（複数まとめて可）
3. CLIP が特徴抽出 → UMAP でマップ生成（自動）
4. 似た画像が近くに集まった2D マップが表示される
5. 同じ色のグループ = 同じクラスタ（ラベルと確信度付き）
6. 画像にホバーで個別分類ラベルを表示

## データフロー

```
画像アップロード
    │
    ├─ CLIP ViT-L/14 → 768次元特徴ベクトル（features.json に保存）
    └─ CLIP ゼロショット分類 → ラベル+確信度（detections.json に保存）

マップ取得リクエスト
    │
    ├─ UMAP → 2次元座標（正規化）
    ├─ K-means（2D空間） → クラスタ割り当て
    └─ CLIP テキスト類似度 → クラスタラベル（一意割り当て）
```

## デプロイ

### フロントエンド

Vercel / Netlify など静的ホスティングに対応。
バックエンドの URL を環境変数で設定：

```bash
# frontend/.env.production
VITE_API_BASE=https://your-backend-url.com
```

### バックエンド

Vercel は**不可**（モデルサイズ・タイムアウト・ファイルシステムの制約）。

| サービス | 特徴 |
|---|---|
| [Railway](https://railway.app) | Docker 対応、無料枠あり |
| [Render](https://render.com) | Docker 対応、スリープあり |
| [Fly.io](https://fly.io) | 永続ボリューム対応 |
| [Hugging Face Spaces](https://huggingface.co/spaces) | GPU 対応、ML 向け |
| AWS EC2 / GCP / Azure | GPU インスタンス利用可 |

Docker でのバックエンド起動例：

```dockerfile
FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY . .
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
```

## ファイル構成

```
image_network/
├── backend/
│   ├── main.py          # FastAPI アプリ
│   ├── requirements.txt
│   ├── uploads/         # アップロード画像（自動生成）
│   ├── features.json    # CLIP 特徴量（自動生成）
│   └── detections.json  # 分類結果（自動生成）
└── frontend/
    ├── src/
    │   ├── App.jsx
    │   ├── App.css
    │   ├── config.js
    │   ├── main.jsx
    │   └── components/
    │       ├── ImageMap.jsx
    │       └── UploadPanel.jsx
    ├── index.html
    ├── package.json
    └── vite.config.js
```
