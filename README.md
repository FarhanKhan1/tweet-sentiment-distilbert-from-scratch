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

## How we measure results

We compute the following classification metrics on the test set.
1. accuracy
2. macro-F1 
3. macro-recall
4. per-class precision and recall
5. A confusion matrix.

Macro-recall is included because it is the metric the TweetEval paper uses for sentiment and we won't be able to compare our scores against the available results.

## Project status

- [x] EDA
- [x] Preprocessing and tokenization
- [ ] Model code
- [ ] Training the 2-, 4-, and 6-layer versions
- [ ] Test evaluation
- [ ] Comparison with the TweetEval paper
- [ ] Final report and slides

## Repository contents

```
01_eda.ipynb             Looking at the data: class balance, tweet length, duplicates
02_preprocessing.ipynb   Cleaning the tweets and turning them into tokens
results/                 Plots, tables, and confusion matrices
```

More notebooks will be added as we go.

## How to run

We work in Google Colab.

1. Open a notebook from this repo in Colab.
2. Install the libraries:
   ```
   pip install torch transformers datasets pandas scikit-learn matplotlib
   ```
3. Run the notebooks in order (01, 02, and so on).

Note: the preprocessing notebook saves the tokenized data to Google Drive, and the training notebook loads it from there.

One thing to be upfront about: we use the pretrained `distilbert-base-uncased` **tokenizer** to split text into tokens. The model itself starts from random weights.

## Papers we are using

- Barbieri et al. (2020). *TweetEval: Unified Benchmark and Comparative Evaluation for Tweet Classification.* Findings of EMNLP. https://arxiv.org/abs/2010.12421
- Vaswani et al. (2017). *Attention Is All You Need.* https://arxiv.org/abs/1706.03762
- Sanh et al. (2019). *DistilBERT, a distilled version of BERT.* https://arxiv.org/abs/1910.01108

## Team

Farhan, Ashfaq Hussain, and Amir.
