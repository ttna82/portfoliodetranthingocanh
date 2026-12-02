# 🏔️ Scene Classification with a CNN

*Individual project · Deep Learning*

**Business problem.** Teach a model to recognise the type of landscape in a photo: buildings, forest, glacier, mountain, sea or street.

**Approach.** Intel Image Classification dataset (Kaggle), resized to 150 × 150. A CNN with three convolution blocks (32, 64, 128 filters), dropout 0.5 and the Adam optimiser, trained for 15 epochs. Evaluation with a classification report, a confusion matrix and a look at misclassified images.

**Tools.** Python, TensorFlow / Keras, scikit-learn, kagglehub, seaborn

**Key findings** (from [`training_log.txt`](training_log.txt))

- Validation accuracy peaks at 82.7% (epoch 13) and ends at 80.0% after 15 epochs
- Training accuracy keeps rising to 95.9% while validation loss is lowest at epoch 3 (0.573) and then climbs to 0.972: the model overfits, so early stopping or augmentation would be the next step

## Code

> **✅ No upload needed.** The script downloads its dataset from Kaggle with `kagglehub`.


[`code/scene_classification_cnn.py`](code/scene_classification_cnn.py)

**How to run**

```bash
pip install tensorflow kagglehub scikit-learn matplotlib seaborn
python code/scene_classification_cnn.py   # downloads the dataset from Kaggle
```

A GPU is strongly recommended: each epoch took about 7.5 minutes in the original Colab run.

[← Back to the portfolio deck](https://ttna82.github.io/portfoliodetranthingocanh/)
