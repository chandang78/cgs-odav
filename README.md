# CGS-ODAV

Object Detection for Autonomous Vehicles.

## Objectives

1. Analyze BDD100K dataset to understand class composition, annotation quality, and dataset biases.
2. Visualize key dataset statistics and distributions through a dashboard.
3. Investigate patterns, correlations, and anomalies relevant to object detection performance.
4. Select and justify a suitable object detection model.
5. Build a modular and reproducible data preparation pipeline.
6. Train the model using transfer learning.
7. Evaluate performance through quantitative metrics and qualitative inspection.
8. Propose next steps and potential improvements.


## Project Structure

```bash
cgs-odav/
├── .streamlit/
│   └── config.toml
├── configs/
│   └── bdd_subset.yaml
├── data/
│   ├── raw/
│   │   ├── images/
│   │   │   ├── train/
│   │   │   └── val/
│   │   └── labels/
│   │       ├── bdd100k_labels_images_train.json
│   │       └── bdd100k_labels_images_val.json
│   └── bdd_yolo_subset/
│       └── images/
│           ├── train/
│           └── val/
│       └── labels/
│           ├── train/
│           └── val/
├── images/
│   └── dashboard.JPG
├── src/
│   ├── data_analysis/
│   │   ├── __init__.py
│   │   ├── analyze_dataset.py
│   │   ├── bdd_parser.py
│   │   └── dashboard.py
│   ├── model_evaluation/
│   │   ├── __init__.py
│   │   └── evaluate_model.py
│   ├── model_training/
│   │   ├── __init__.py
│   │   ├── compute_dataset_stats.py
│   │   ├── prepare_dataset.py
│   │   └── train_model.py
│   └── __init__.py
├── .dockerignore
├── .gitignore
├── .pylintrc
├── docker-compose.yml
├── Dockerfile
├── README.md
├── Assignment Documentation.pdf
└── requirements.txt
```


## Setup

1. **Clone the repository**

   ```bash
   git clone https://github.com/chandang78/cgs-odav.git
   cd cgs-odav
   ```

2. **Copy the Dataset**

   Copy images and annotation files into `data/raw` as follows:

   - Copy image folders:
     - `<BDD100K_ROOT>/images/100k/train` -> `data/raw/images/train`
     - `<BDD100K_ROOT>/images/100k/val` -> `data/raw/images/val`
   - Copy annotation files:
     - `<BDD100K_ROOT>/labels/bdd100k_labels_images_train.json` -> `data/raw/labels/bdd100k_labels_images_train.json`
     - `<BDD100K_ROOT>/labels/bdd100k_labels_images_val.json` -> `data/raw/labels/bdd100k_labels_images_val.json`


## Usage

1. **Build the container**

   ```bash
   docker-compose build
   ```
   This might take a few minutes to setup the container.

2. **Analyze the dataset**

   ```bash
   docker-compose run --rm -p 8501:8501 cgs-odav python src/data_analysis/analyze_dataset.py
   ```
   You should see the following output in your terminal:
   ```bash
   2026-02-11 04:18:30,707 - INFO - ===================================
   2026-02-11 04:18:30,711 - INFO - Launching interactive dashboard...
   2026-02-11 04:18:30,711 - INFO - ===================================
   2026-02-11 04:18:30,711 - INFO - Dashboard will be available at: http://localhost:8501
   2026-02-11 04:18:30,712 - INFO - Press Ctrl+C twice in the terminal to stop the dashboard
   
     You can now view your Streamlit app in your browser.
   
     Local URL: http://localhost:8501
     Network URL: http://10.79.85.89:8501
     External URL: http://223.227.21.255:8501
   ```

   Open your browser and navigate to `http://localhost:8501` to view the dashboard.

   It might take a couple of minutes to parse the annotations and compute the statistics. You should see the stats on the dashboard as shown in the image below:
   
   ![Dashboard](images/dashboard.JPG)

   In case you get any errors, please click on the "Reload" button at the top right corner to reload the dashboard.

3. **Train the Model**
   
   a. Prepare the dataset - This will create a subset of the BDD100K dataset and convert the annotations to YOLO format
      ```bash
      # Default training and validation subset sizes are 100 and 20 respectively
      docker-compose run --rm cgs-odav python src/model_training/prepare_dataset.py
      
      # You can also specify the training and validation sizes
      docker-compose run --rm cgs-odav python src/model_training/prepare_dataset.py --train-size 500 --val-size 100
      ```

      You should see an output similar to the one shown below:
      ```bash
      2026-02-11 14:07:27,926 - INFO - Loading train annotations: /app/data/raw/labels/bdd100k_labels_images_train.json
      2026-02-11 14:08:22,796 - INFO - Loading val annotations: /app/data/raw/labels/bdd100k_labels_images_val.json

      2026-02-11 14:11:24,648 - INFO - Prepared train subset: 100 images, 1800 objects
      2026-02-11 14:11:49,652 - INFO - Prepared val subset: 20 images, 325 objects
      2026-02-11 14:11:49,654 - INFO - ========================================
      2026-02-11 14:11:49,654 - INFO - Subset preparation complete
      2026-02-11 14:11:49,654 - INFO - Output root: /app/data/bdd_yolo_subset
      2026-02-11 14:11:49,654 - INFO - Train images: 100 | Train objects: 1800
      2026-02-11 14:11:49,654 - INFO - Val images: 20   | Val objects: 325
      2026-02-11 14:11:49,654 - INFO - ========================================
      ```

   b. Train the model
      ```bash
      # Default epochs and batch size are 1 and 4 respectively
      docker-compose run --rm cgs-odav python src/model_training/train_model.py

      # You can also specify the epochs and batch size
      docker-compose run --rm cgs-odav python src/model_training/train_model.py --epochs 5 --batch 8
      ```

      By default, the model weights and other artifacts are saved in the `runs/detect/experiments/exp1/yolov8_bdd_subset` directory.

4. **Evaluate the Model**
   ```bash
   docker-compose run --rm cgs-odav python src/model_evaluation/evaluate_model.py

   # You can also specify the weights, data config, validation images, and device
   docker-compose run --rm cgs-odav python src/model_evaluation/evaluate_model.py --weights "runs/detect/experiments/exp1/yolov8_bdd_subset/weights/best.pt" --data-config "configs/bdd_subset.yaml" --val-images "data/bdd_yolo_subset/images/val" --device cpu
   ```

   By default, the evaluation results and qualitative predictions can be found at `runs/detect/outputs` directory.

   You should see an output similar to the one shown below:
   ```bash
   2026-02-11 17:19:42,160 - INFO - Validation complete. Quantitative summary:
   2026-02-11 17:19:42,160 - INFO -   mAP50-95: 0.1288
   2026-02-11 17:19:42,160 - INFO -   mAP50: 0.2480
   2026-02-11 17:19:42,161 - INFO -   Precision: 0.4758
   2026-02-11 17:19:42,161 - INFO -   Recall: 0.2475
   2026-02-11 17:19:42,161 - INFO -   Fitness: 0.1288
   2026-02-11 17:19:42,161 - INFO - Per-class AP50-95:
   2026-02-11 17:19:42,161 - INFO -   car: 0.3519
   2026-02-11 17:19:42,162 - INFO -   bus: 0.1685
   2026-02-11 17:19:42,162 - INFO -   train: 0.0000
   2026-02-11 17:19:42,162 - INFO -   person: 0.1317
   2026-02-11 17:19:42,162 - INFO -   rider: 0.0949
   2026-02-11 17:19:42,162 - INFO -   traffic light: 0.0752
   2026-02-11 17:19:42,162 - INFO -   traffic sign: 0.1451
   2026-02-11 17:19:42,162 - INFO -   truck: 0.2018
   2026-02-11 17:19:42,162 - INFO -   bike: 0.1009
   2026-02-11 17:19:42,162 - INFO -   motor: 0.0180
   2026-02-11 17:19:42,162 - INFO - Running qualitative evaluation (predict on validation images)...
   Results saved to /app/runs/detect/outputs/predictions/bdd_subset_predictions
   2026-02-11 17:20:41,103 - INFO - Inference runtime on val dataset (ms/image):
   2026-02-11 17:20:41,103 - INFO -   min: 48.49
   2026-02-11 17:20:41,104 - INFO -   max: 523.99
   2026-02-11 17:20:41,104 - INFO -   median: 67.60
   2026-02-11 17:20:41,104 - INFO - Prediction artifacts saved under outputs/predictions/bdd_subset_predictions
   ```

## Documentation

    Refer to `Assignment Documentation.pdf` for the assignment documentation.
---