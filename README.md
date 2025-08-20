cd "D:\final project\multimodal-emotion-project"
.\venv\Scripts\activate

# This line generates the mixed dataset — make sure to run it first.
python script/build_all.py `
  --dataset_dir dataset `
  --out_dir data/processed `
  --train_ratio 0.8 `
  --val_ratio 0.10 `
  --test_ratio 0.1 `
  --seed 42 `
  --ocr_langs en
  
  # This line generates the normal text-image dataset.
python script/build_nomeme.py --input data/processed/all_data.csv --out_dir data/processed/normal_baseline --total 4000 --train_ratio 0.8 --val_ratio 0.1 --test_ratio 0.1 --seed 42 --image_root dataset

# If training fails, it may be due to a corrupted image.
# Simply delete the corresponding row in the CSV file manually,
# or use my script: remove_bad_images.
