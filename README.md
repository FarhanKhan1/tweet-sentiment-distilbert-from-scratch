# Tweet Sentiment Analysis with Tranformer-based Model Built from Scratch

We have built a Transformer encoder from scratch in raw PyTorch, then stacked it `n` times and trained it to read a tweet and classify it to one of the following classes. 
1. **negative**
2. **neutral**
3. **positive**

The model implements the ideas in a research paper, *Attention Is All You Need*, and uses a DistilBERT-style (a very famous distilled varient of BERT model) layout.

## What we are doing

- We write the Transformer encoder ourselves, including layers like embeddings, multi-head self-attention, feed-forward, classification head, which means we do not use any pretrained model weights.
- We train 3 different varients of the same architecture with 2, 4, and 6 layers, to find the impact of the layers(depth) on results.
- We compare our results with the baselines published in the TweetEval paper.

## Dataset

Following are the details of the data we are working with. We use the sentiment part of [TweetEval](https://huggingface.co/datasets/cardiffnlp/tweet_eval/viewer/sentiment). The dataset is available on Huggingface.

| Split | Tweets |
|---|---|
| Train | 45,615 |
| Validation | 2,000 |
| Test | 12,284 |

Following Labels are classified in the dataset.

Labels: 0 = negative, 1 = neutral, 2 = positive.

While performing EDA, we Noticed two things.
1. **The classes imbalance:** Only about 15% of the training tweets belong to the negative class. 
2. The test split has a different class mix (Proportion of the number of rows) from the training split. 

Because of the mentioned reasons, we report macro-F1 and macro-recall. The reason is, accuracy alone cannot prove as accuracy is not robust to class imbalance issue.

Other EDA findings: there are no missing values, 29 duplicate tweets in the training split (kept), and no tweet appears in more than one split, so there is no train/test leakage. Tweets are short (95% have 27 words or fewer).

![EDA plots](results/eda_class_and_length.png)

## Preprocessing

- Escaped unicode characters (like `\u2019`) are decoded and the quotes wrapping some tweets are removed.
- `@user` and hashtags are kept as they are.
- Tweets are tokenized with the pretrained `distilbert-base-uncased` tokenizer and padded or truncated to 64 tokens (only 2 training tweets are longer than 64 tokens).

## How we measure results

We compute the following classification metrics on the test set.
1. accuracy
2. macro-F1 
3. macro-recall
4. per-class precision and recall
5. A confusion matrix.

Macro-recall is included because it is the metric the TweetEval paper uses for sentiment and we won't be able to compare our scores against the available results.

## Model and training setup

The same architecture is trained three times, changing only the number of layers.

| Variant | Parameters | Time per epoch (Colab T4) |
|---|---|---|
| 2 layers | 38,260,227 | ~102 s |
| 4 layers | 52,435,971 | ~196 s |
| 6 layers | 66,611,715 | ~288 s |

- Hidden size 768, 12 attention heads, feed-forward size 3072, dropout 0.1, classification from the first (`[CLS]`) token.
- Loss: cross-entropy with class weights (the rarer the class in training, the higher its weight).
- Optimizer: AdamW, learning rate 1e-4, weight decay 0.01, with 10% warmup and then linear decay.
- Batch size 32, 8 epochs, gradient clipping at 1.0, random seed 42.
- After every epoch the model is scored on the validation split, and the checkpoint with the best validation macro-F1 is kept. The test split is used only once, at the end.

## Results

Scores on the test split (12,284 tweets), using the best checkpoint of each variant:

| Variant | Accuracy | Macro-F1 | Macro-recall |
|---|---|---|---|
| 2 layers | 0.5750 | 0.5566 | 0.5565 |
| 4 layers | 0.5742 | 0.5534 | 0.5523 |
| 6 layers | 0.5707 | 0.5481 | 0.5479 |

Best validation macro-F1: 0.608 (2 layers), 0.605 (4 layers), 0.611 (6 layers).

Recall per class on the test split:

| Variant | Negative | Neutral | Positive |
|---|---|---|---|
| 2 layers | 44.3% | 67.1% | 55.5% |
| 4 layers | 43.2% | 68.2% | 54.3% |
| 6 layers | 41.5% | 68.6% | 54.3% |

![Confusion matrices](results/confusion_matrices.png)

![Training curves](results/training_curves.png)

What we observed:
- Depth made no clear difference. The three variants are within 0.01 macro-F1 of each other, while the deeper ones take about three times longer to train.
- All variants overfit: training loss keeps falling, while validation loss starts rising after the first few epochs.
- Negative is the weakest class. Nearly half of the negative test tweets are predicted as neutral. Most mistakes involve the neutral class, and negative-versus-positive mistakes are rare.
- Test scores are lower than validation scores. Likely reasons are the different class mix in the test split and overfitting.


## Comparison with the TweetEval paper

The scores reported in the paper and the scores we obtained are kept in separate tables. Both use macro-recall on the test split of the sentiment task.

Results reported in the paper (Barbieri et al., 2020):

| Model | Macro-recall |
|---|---|
| BLSTM | 58.3 |
| FastText | 62.9 |
| SVM | 62.9 |
| RoBERTa-base | 71.3 |
| RoBERTa + extra Twitter training | 72.6 |
| RoBERTa from scratch on Twitter | 69.1 |

Results obtained by our group:

| Model | Macro-recall |
|---|---|
| Ours: 2 layers, from scratch | 55.7 |
| Ours: 4 layers, from scratch | 55.2 |
| Ours: 6 layers, from scratch | 54.8 |

![Paper vs. our models](results/paper_comparison.png)

Gray bars are the results reported in the paper and blue bars are our models.

What we observed:
- Our best model (2 layers, 55.7) is 2.6 points below the paper's BLSTM, 7.2 points below FastText and SVM, and about 16 points below the RoBERTa models.

Possible reasons for the differences:
- **No pretraining:** the RoBERTa models learned from very large amounts of text before seeing any tweets, while our models start from random weights and learn only from about 45k tweets.
- **Small training data:** this is likely why more layers did not help and why our models overfit.
- **Dataset version and splits:** the paper lists 45,389 train and 11,906 test tweets for sentiment, while the Hugging Face version we used has 45,615 and 12,284.
- **Implementation details:** preprocessing, tokenizer, hyperparameters (we did little tuning), and hardware are different.
- **Evaluation protocol:** we chose the best checkpoint using a validation set of only 2,000 tweets.

We did not reproduce the paper. We only compare our results with the numbers it publishes, and our setup is not the same as the authors' setup.

## Project status

- [x] EDA
- [x] Preprocessing and tokenization
- [x] Model code
- [x] Training the 2-, 4-, and 6-layer versions
- [x] Test evaluation
- [x] Comparison with the TweetEval paper
- [ ] Final report and slides

## Repository contents

```
1_eda.ipynb              Looking at the data: class balance, tweet length, duplicates
02_preprocessing.ipynb   Cleaning the tweets and turning them into tokens
03_model.ipynb           The Transformer encoder (embeddings, attention, blocks, classifier)
04_training.ipynb        Training the 2-, 4-, and 6-layer versions and testing them
05_paper_comparison.ipynb  Comparing our test results with the TweetEval paper
results/                 Plots, tables, and confusion matrices
requirements.txt         Library versions we used
Proposal.docx            Project proposal
```

More notebooks will be added as we go.

## How to run

We work in Google Colab.

1. Open a notebook from this repo in Colab.
2. Install the libraries:
   ```
   pip install torch transformers datasets pandas scikit-learn matplotlib
   ```
   Or install the exact versions we used:
   ```
   pip install -r requirements.txt
   ```
3. Run the notebooks in order (01, 02, and so on).

Note: the preprocessing notebook saves the tokenized data to Google Drive, and the training notebook loads it from there. The trained model checkpoints are also saved to Google Drive and are not stored in this repo.

One thing to be upfront about: we use the pretrained `distilbert-base-uncased` **tokenizer** to split text into tokens. The model itself starts from random weights.

## Papers we are using

- Barbieri et al. (2020). *TweetEval: Unified Benchmark and Comparative Evaluation for Tweet Classification.* Findings of EMNLP. https://arxiv.org/abs/2010.12421
- Vaswani et al. (2017). *Attention Is All You Need.* https://arxiv.org/abs/1706.03762
- Sanh et al. (2019). *DistilBERT, a distilled version of BERT.* https://arxiv.org/abs/1910.01108

## Team

Farhan, Ashfaq Hussain, and Amir.
