# pulomonary-AI-care-system

## Train the model

Place your dataset in this folder structure:

```text
dataset/
  COVID/
  Lung_Opacity/
  Normal/
  Viral Pneumonia/
```

Each class folder should contain chest X-ray images such as `.png`, `.jpg`, or `.jpeg`.

Run training with:

```bash
cd backend
python3 train_model.py --data-dir /absolute/path/to/dataset --output densenet121_retrained.keras
```

Optional flags:

```bash
python3 train_model.py \
  --data-dir /absolute/path/to/dataset \
  --output densenet121_retrained.keras \
  --epochs-head 5 \
  --epochs-finetune 8 \
  --batch-size 16 \
  --validation-split 0.2
```

After training, point the backend at the new model with:

```bash
MODEL_FILENAME=densenet121_retrained.keras python3 app.py
```
