# News topics with Spark

This program groups 7,600 news articles by topic without being told any topics. I wrote it in PySpark for my Big Data Analytics course at KFUPM in fall 2026.

## How it works

1. **Clean the text:** lowercase, letters only, no common words like "the" or "and".
2. **Turn text into numbers:** TF-IDF gives each article 2,000 numbers. Words that appear in fewer articles count more.
3. **Group the articles:** K-means tries 2 to 7 groups, and I compare the scores to pick one.
4. **Split the data:** I train the same model on 3 separate parts of the data and compare them with the full model.

## Results

The best score came from 4 groups:

| Group | Articles | Top words |
| --- | --- | --- |
| General news and sports | 6,286 (83%) | first, two, world, game |
| Oil and stocks | 595 (8%) | oil, prices, stocks, profit |
| Middle East news | 535 (7%) | iraq, killed, baghdad, gaza |
| Mobile phones and Linux | 184 (2%) | mobile, linux, phone, nokia |

![Articles colored by group, for the full data and for each of the 3 parts](images/project_task4_clusters_pca.png)

Training on a third of the data gave worse groups. The average silhouette score, which shows how well the groups are separated, was -0.010, against 0.005 for the full data.

![Scores and training time for the full data and the 3 parts](images/project_task3_comparison.png)

## Limits

- 83% of the articles stay in one general group, and every score is close to 0, so the groups overlap a lot.
- The score for 6 groups is worse than for 5, because K-means can stop before it finds the best answer.
- The 3 parts train faster mainly because each one has a third of the data.

## Run it

You need Linux (or WSL on Windows), Python 3.10 or newer, and Java 17 or 21.

```bash
pip install -r requirements.txt
curl -L -o ag_news.csv https://raw.githubusercontent.com/mhjabreel/CharCnn_Keras/master/data/ag_news_csv/test.csv
python project_kmeans.py
```

It takes about a minute, prints the results and saves 3 charts.

## Data

The articles are the test set of [AG News](https://github.com/mhjabreel/CharCnn_Keras), from Zhang, Zhao and LeCun (2015).
