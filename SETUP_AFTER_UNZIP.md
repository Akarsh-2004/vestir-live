# After Unzipping

1. Read **SHARE_CONTEXT.md** first.
2. Copy `.env` from your secrets store (not included in share bundle).
3. Backend:
   ```
   cd "sandbox_vestir_new_pipeline 2\backend"
   python -m venv .venv
   .\.venv\Scripts\pip install -r requirements.txt
   ```
4. Frontend:
   ```
   cd "sandbox_vestir_new_pipeline 2\frontend"
   npm install
   npm run dev
   ```
5. Dataset (pick ONE):
   - `garment-classifier.v1i.yolov8.zip` → extract to `data/datasets/garment-classifier/`
   - OR `data/garment-classifier-extracted.zip` → extract to `data/datasets/`
6. Optional: copy `best.pt` to `data/models/garment-classifier/weights/best.pt` if you have trained weights.
7. YOLO base weights (`yolo11s-seg.pt`, `yolo11n.pt`) auto-download on first run.

Run backend: `.\start_live_scan_dev.ps1`  
Open UI: http://localhost:5188 → + → Live scan
