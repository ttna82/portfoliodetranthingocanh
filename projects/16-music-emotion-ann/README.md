# 🎵 Song Emotion Classifier

*Individual project · Deep Learning*

**Business problem.** Can a song's acoustic features tell us its mood: relaxed, happy, sad or angry?

**Approach.** 400 songs with 50 acoustic features, standardised and split 70/30. Three neural networks compared: a single hidden layer, two hidden layers, and a wider two-layer network with dropout. The best one by validation accuracy is analysed with learning curves, a confusion matrix, a classification report and its misclassified songs.

**Tools.** Python, TensorFlow / Keras, scikit-learn, pandas, seaborn

## Code

[`code/music_emotion_ann.py`](code/music_emotion_ann.py)

**How to run**

```bash
pip install tensorflow scikit-learn pandas matplotlib seaborn
python code/music_emotion_ann.py
```

Put `Acoustic Features.csv` (first column `Class`, then 50 features) in the working directory.

[← Back to the portfolio deck](https://ttna82.github.io/portfoliodetranthingocanh/)
