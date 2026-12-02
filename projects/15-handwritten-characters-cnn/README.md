# ✍️ Handwritten Character Recognition

*Group project · Deep Learning (Group 8)*

**Business problem.** Read handwritten letters and digits automatically, the first step of any OCR system.

**Approach.** Kaggle handwritten-characters dataset in greyscale at 32 × 32, using 20% of it to keep training fast. A three-block CNN with dropout, a lowered Adam learning rate to avoid mode collapse, and early stopping on validation accuracy. Evaluation with a classification report over all character classes, a confusion matrix and examples of errors.

**Tools.** Python, TensorFlow / Keras, scikit-learn, kagglehub, seaborn

## Code

> **✅ No upload needed.** The script downloads its dataset from Kaggle with `kagglehub`.


[`code/handwritten_characters_cnn.py`](code/handwritten_characters_cnn.py)

**How to run**

```bash
pip install tensorflow kagglehub scikit-learn matplotlib seaborn
python code/handwritten_characters_cnn.py   # downloads the dataset from Kaggle
```

Change `FRACTION` in section 4 to train on more of the data.

[← Back to the portfolio deck](https://ttna82.github.io/portfoliodetranthingocanh/)
