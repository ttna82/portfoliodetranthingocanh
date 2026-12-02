# 🖼️ AI vs Human Image Detector

*Group project · AI & Big Data*

**Business problem.** AI-generated images now fool the human eye. Media, e-commerce and marketing teams need detection that scales.

**Approach.** 40,000 images, enriched to 70,440. 241 handcrafted features (colour, texture, FFT noise), 11 algorithms benchmarked with 5-fold tuning, compared with deep learning, then shipped as a prototype app.

**Tools.** Python, scikit-learn, HistGradientBoosting, LBP · GLCM · HOG · FFT, ConvNeXt / ViT (benchmark)

**Key findings**

- HistGradientBoosting: 94.83% accuracy on the balanced set, 81.13% on the enriched set
- About 0.01 s per image, against 147 ms for deep learning
- Advice: send 40–60% confidence scores to human review

**Original project:** [Group 4 - AI and Big Data project.pdf](<./Group 4 - AI and Big Data project.pdf>)

## Code

> **📂 Dataset needed (not included).** Upload to Google Drive, in `MyDrive/Ai and Big Data Project/`:
>
> - `group4.zip` (the 40,000 images)
> - `labels_group4(in).csv`


[`code/model_size_comparison.py`](code/model_size_comparison.py): the experiment that asks how much data each model needs. It builds stratified samples of 10%, 20%, 50% and 70% of the 40,000 images straight from the zip, extracts handcrafted features (colour, LBP, GLCM, FFT, edges) for XGBoost, LightGBM and CatBoost, fine-tunes a small Vision Transformer and a noise-residual CNN, and charts accuracy, AUC and training time against dataset size.

**How to run.** Written for Google Colab with the dataset on Google Drive (`group4.zip` and the labels CSV in `MyDrive/Ai and Big Data Project`). The file is a sequence of notebook cells marked `# %%`; run them in order. Needs `xgboost lightgbm catboost opencv-python scikit-image tensorflow torch transformers`.

[← Back to the portfolio deck](https://ttna82.github.io/portfoliodetranthingocanh/#aiimg)
