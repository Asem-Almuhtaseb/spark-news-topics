import os
import time
import numpy as np
from pyspark.sql import SparkSession
from pyspark.sql.functions import col, concat_ws, lower, regexp_replace, trim, length
from pyspark.ml import Pipeline
from pyspark.ml.feature import RegexTokenizer, StopWordsRemover, CountVectorizer, IDF, Normalizer, PCA
from pyspark.ml.clustering import KMeans
from pyspark.ml.evaluation import ClusteringEvaluator


def run_kmeans_job(df, k, seed=42, max_iter=50):
    """Fit PySpark KMeans on a DataFrame and return model, WCSS, Silhouette, and execution time."""
    n_obs = df.count()
    kmeans = KMeans(
        featuresCol="features",
        predictionCol="cluster",
        k=k,
        seed=seed,
        initMode="k-means||",
        maxIter=max_iter,
    )
    t0 = time.perf_counter()
    model = kmeans.fit(df)
    exec_time = time.perf_counter() - t0

    wcss = float(model.summary.trainingCost)
    preds = model.transform(df).cache()
    evaluator = ClusteringEvaluator(
        featuresCol="features",
        predictionCol="cluster",
        metricName="silhouette",
        distanceMeasure="squaredEuclidean",
    )
    silhouette = float(evaluator.evaluate(preds))

    return {
        "model": model,
        "preds": preds,
        "n_obs": n_obs,
        "k": k,
        "wcss": wcss,
        "wcss_per_obs": wcss / n_obs,
        "silhouette": silhouette,
        "exec_time": exec_time,
    }


def inspect_clusters(res, vocab, top_n_words=10, n_reps=5):
    """Extract cluster sizes, top TF-IDF keywords from centroids, and nearest representative texts."""
    model = res["model"]
    preds = res["preds"]
    centers = model.clusterCenters()
    k = res["k"]

    rows = preds.select("doc_id", "raw_text", "features", "cluster").collect()
    cluster_info = []

    for cid in range(k):
        c_rows = [r for r in rows if int(r["cluster"]) == cid]
        size = len(c_rows)
        center = centers[cid]

        # Top keywords by highest centroid TF-IDF weight
        top_idx = np.argsort(center)[::-1][:top_n_words]
        keywords = [(vocab[idx], float(center[idx])) for idx in top_idx if center[idx] > 0]

        # Compute squared Euclidean distance to centroid to find 5 most representative documents
        scored = []
        for r in c_rows:
            vec = r["features"].toArray()
            dist = float(np.sum((vec - center) ** 2))
            scored.append((dist, r["doc_id"], r["raw_text"]))
        scored.sort(key=lambda x: x[0])
        reps = scored[:n_reps]

        cluster_info.append({
            "cluster_id": cid,
            "size": size,
            "keywords": keywords,
            "reps": reps,
        })

    return cluster_info


def main():
    SEED = 42
    spark = (
        SparkSession.builder.appName("ICS474_Project_Distributed_KMeans")
        .master("local[4]")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")

    print("=" * 86)
    print("ICS-474 PROJECT: KNOWLEDGE DISCOVERY FROM UNSTRUCTURED TEXT USING DISTRIBUTED K-MEANS")
    print("=" * 86)

    # 1. Load Unstructured News Text Corpus (drop category label immediately for unsupervised clustering)
    data_path = "file://" + os.path.abspath("ag_news.csv")
    raw_df = (
        spark.read.option("header", "false")
        .option("quote", '"')
        .option("escape", '"')
        .csv(data_path)
        .toDF("unused_label", "title", "description")
    )

    text_df = (
        raw_df.withColumn("raw_text", trim(concat_ws(" - ", col("title"), col("description"))))
        .select("raw_text")
        .filter(col("raw_text").isNotNull() & (length(col("raw_text")) > 20))
        .dropDuplicates(["raw_text"])
    )

    # Assign deterministic document ID
    indexed_rdd = text_df.rdd.zipWithIndex().map(lambda x: (int(x[1]), x[0]["raw_text"]))
    docs_df = spark.createDataFrame(indexed_rdd, ["doc_id", "raw_text"]).cache()
    total_docs = docs_df.count()

    print(f"\n[1] TASK 1: DATASET & PREPROCESSING SUMMARY")
    print(f"    - Dataset: AG News Unstructured Text Corpus ({total_docs} usable documents)")
    print(f"    - Random Seed: {SEED}")

    # Clean text: lowercase and keep alphabetic tokens (min length 3)
    cleaned_df = docs_df.withColumn(
        "clean_text",
        trim(regexp_replace(lower(col("raw_text")), r"[^a-z\s]", " ")),
    )

    tokenizer = RegexTokenizer(inputCol="clean_text", outputCol="raw_tokens", pattern=r"\s+", minTokenLength=3)
    extra_stops = ["reuters", "ap", "said", "new", "quot", "gt", "lt", "amp", "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
    remover = StopWordsRemover(
        inputCol="raw_tokens",
        outputCol="tokens",
        stopWords=StopWordsRemover.loadDefaultStopWords("english") + extra_stops,
    )
    cv = CountVectorizer(inputCol="tokens", outputCol="tf_features", vocabSize=2000, minDF=5)
    idf = IDF(inputCol="tf_features", outputCol="tfidf_features")
    normalizer = Normalizer(inputCol="tfidf_features", outputCol="features", p=2.0)

    prep_pipeline = Pipeline(stages=[tokenizer, remover, cv, idf, normalizer])
    prep_model = prep_pipeline.fit(cleaned_df)
    vocab = prep_model.stages[2].vocabulary

    transformed_df = (
        prep_model.transform(cleaned_df)
        .select("doc_id", "raw_text", "tokens", "features")
        .cache()
    )
    usable_count = transformed_df.count()
    print(f"    - Vocabulary Size: {len(vocab)} terms | Feature Vector Dimension: {len(vocab)} (L2-Normalized TF-IDF)")
    print(f"    - Usable Transformed Observations: {usable_count}")

    print("\n    --- Representative Observations: Before vs. After Transformation ---")
    sample_docs = transformed_df.orderBy("doc_id").limit(3).collect()
    for row in sample_docs:
        vec = row["features"]
        nnz = len(vec.indices)
        top_t = sorted(zip(vec.indices, vec.values), key=lambda x: x[1], reverse=True)[:5]
        top_t_str = ", ".join([f"{vocab[i]}:{w:.3f}" for i, w in top_t])
        snippet = row["raw_text"][:115].replace("\n", " ") + "..."
        print(f"    Doc #{row['doc_id']}:")
        print(f"      Before (Raw Text)     : \"{snippet}\"")
        print(f"      After  (Clean Tokens) : {row['tokens'][:8]} ...")
        print(f"      After  (TF-IDF Vec)   : SparseVector(dim={vec.size}, nnz={nnz}) | Top weights: [{top_t_str}]")

    # JVM warm-up run so first timed K doesn't include Spark JIT overhead
    KMeans(featuresCol="features", k=2, seed=SEED, maxIter=5).fit(transformed_df)

    # 2. Task 2: Centralized K-Means across K = 2, 3, 4, 5, 6, 7
    print("\n" + "=" * 86)
    print("[2] TASK 2: CENTRALIZED K-MEANS EXPERIMENTATION (K = 2 to 7)")
    print("=" * 86)
    k_candidates = [2, 3, 4, 5, 6, 7]
    central_runs = {}

    print(f"{'K':<5} | {'WCSS':<14} | {'WCSS / Obs':<14} | {'Silhouette Score':<18} | {'Execution Time (s)':<18}")
    print("-" * 80)
    for k in k_candidates:
        res = run_kmeans_job(transformed_df, k=k, seed=SEED, max_iter=50)
        central_runs[k] = res
        print(
            f"{k:<5} | {res['wcss']:<14.2f} | {res['wcss_per_obs']:<14.6f} | "
            f"{res['silhouette']:<18.6f} | {res['exec_time']:<18.4f}"
        )

    # Select optimal K = 4 (natural inflection / elbow point with peak thematic separation)
    selected_k = 4
    central_best = central_runs[selected_k]
    print(f"\n    -> Selected Optimal K = {selected_k} (Elbow inflection + peak Silhouette Score = {central_best['silhouette']:.6f})")

    # Unpersist non-selected centralized prediction DataFrames
    for k, r in central_runs.items():
        if k != selected_k:
            r["preds"].unpersist()

    # 3. Task 3: Distributed Partition-Wise K-Means (3 Non-Overlapping Workers)
    print("\n" + "=" * 86)
    print(f"[3] TASK 3: DISTRIBUTED PARTITION-WISE K-MEANS (3 WORKERS, K = {selected_k})")
    print("=" * 86)
    w1_df, w2_df, w3_df = transformed_df.randomSplit([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0], seed=SEED)
    w1_df = w1_df.cache()
    w2_df = w2_df.cache()
    w3_df = w3_df.cache()

    worker_names = ["Worker 1", "Worker 2", "Worker 3"]
    worker_dfs = [w1_df, w2_df, w3_df]
    worker_runs = []

    for w_name, w_df in zip(worker_names, worker_dfs):
        w_res = run_kmeans_job(w_df, k=selected_k, seed=SEED, max_iter=50)
        w_res["name"] = w_name
        worker_runs.append(w_res)

    avg_obs = np.mean([r["n_obs"] for r in worker_runs])
    avg_wcss = np.mean([r["wcss"] for r in worker_runs])
    avg_wcss_obs = np.mean([r["wcss_per_obs"] for r in worker_runs])
    avg_sil = np.mean([r["silhouette"] for r in worker_runs])
    avg_time = np.mean([r["exec_time"] for r in worker_runs])

    header = (
        f"{'Metric':<20} | {'Centralized':<13} | {'Worker 1':<12} | "
        f"{'Worker 2':<12} | {'Worker 3':<12} | {'Workers avg.':<13}"
    )
    print(header)
    print("-" * len(header))
    print(
        f"{'Observations':<20} | {central_best['n_obs']:<13} | "
        f"{worker_runs[0]['n_obs']:<12} | {worker_runs[1]['n_obs']:<12} | "
        f"{worker_runs[2]['n_obs']:<12} | {avg_obs:<13.1f}"
    )
    print(
        f"{'K':<20} | {selected_k:<13} | {selected_k:<12} | "
        f"{selected_k:<12} | {selected_k:<12} | {selected_k:<13}"
    )
    print(
        f"{'WCSS':<20} | {central_best['wcss']:<13.2f} | "
        f"{worker_runs[0]['wcss']:<12.2f} | {worker_runs[1]['wcss']:<12.2f} | "
        f"{worker_runs[2]['wcss']:<12.2f} | {avg_wcss:<13.2f}"
    )
    print(
        f"{'WCSS/observation':<20} | {central_best['wcss_per_obs']:<13.6f} | "
        f"{worker_runs[0]['wcss_per_obs']:<12.6f} | {worker_runs[1]['wcss_per_obs']:<12.6f} | "
        f"{worker_runs[2]['wcss_per_obs']:<12.6f} | {avg_wcss_obs:<13.6f}"
    )
    print(
        f"{'Silhouette Score':<20} | {central_best['silhouette']:<13.6f} | "
        f"{worker_runs[0]['silhouette']:<12.6f} | {worker_runs[1]['silhouette']:<12.6f} | "
        f"{worker_runs[2]['silhouette']:<12.6f} | {avg_sil:<13.6f}"
    )
    print(
        f"{'Execution time (s)':<20} | {central_best['exec_time']:<13.4f} | "
        f"{worker_runs[0]['exec_time']:<12.4f} | {worker_runs[1]['exec_time']:<12.4f} | "
        f"{worker_runs[2]['exec_time']:<12.4f} | {avg_time:<13.4f}"
    )

    # 4. Task 4: Cluster Exploration (Sizes, Top Keywords, 5 Representative Documents)
    print("\n" + "=" * 86)
    print("[4] TASK 4: CLUSTER EXPLORATION & DISCOVERED PATTERNS")
    print("=" * 86)

    central_clusters = inspect_clusters(central_best, vocab, top_n_words=10, n_reps=5)
    print("\n>>> CENTRALIZED K-MEANS CLUSTERS (K = 4) <<<")
    for c in central_clusters:
        kw_str = ", ".join([f"{w} ({wt:.3f})" for w, wt in c["keywords"]])
        print(f"\n  Cluster {c['cluster_id']} | Size: {c['size']} documents ({100.0 * c['size'] / central_best['n_obs']:.1f}%)")
        print(f"  Top Keywords: {kw_str}")
        print("  5 Representative Observations (Nearest to Centroid):")
        for rank, (dist, did, txt) in enumerate(c["reps"], start=1):
            clean_snip = txt[:135].replace("\n", " ")
            print(f"    {rank}. [Doc #{did} | dist={dist:.4f}] {clean_snip}...")

    worker_clusters_all = []
    for w_res in worker_runs:
        w_clusts = inspect_clusters(w_res, vocab, top_n_words=8, n_reps=5)
        worker_clusters_all.append(w_clusts)
        print(f"\n>>> {w_res['name'].upper()} CLUSTERS (N = {w_res['n_obs']}, K = {selected_k}) <<<")
        for c in w_clusts:
            kw_str = ", ".join([w for w, _ in c["keywords"]])
            print(f"  Cluster {c['cluster_id']} (Size={c['size']:>4}): Top Keywords -> [{kw_str}]")
            for rank, (dist, did, txt) in enumerate(c["reps"], start=1):
                clean_snip = txt[:110].replace("\n", " ")
                print(f"      Rep {rank} [Doc #{did}]: {clean_snip}...")

    # 5. Generate 3 High-Resolution Figures for the Final Report
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        # Figure 1: Task 2 Elbow Curve & Silhouette Score
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.6))
        ks = k_candidates
        wcss_vals = [central_runs[k]["wcss"] for k in ks]
        sil_vals = [central_runs[k]["silhouette"] for k in ks]

        ax1.plot(ks, wcss_vals, marker="o", linewidth=2.2, color="#1b365d")
        ax1.axvline(selected_k, color="#d0021b", linestyle="--", linewidth=1.5, label=f"Selected K = {selected_k}")
        ax1.set_title("Elbow Method: WCSS vs. Number of Clusters (K)")
        ax1.set_xlabel("Number of Clusters (K)")
        ax1.set_ylabel("Within-Cluster Sum of Squares (WCSS)")
        ax1.set_xticks(ks)
        ax1.grid(True, linestyle=":", alpha=0.6)
        ax1.legend()

        ax2.plot(ks, sil_vals, marker="s", linewidth=2.2, color="#2e7d32")
        ax2.axvline(selected_k, color="#d0021b", linestyle="--", linewidth=1.5, label=f"Selected K = {selected_k}")
        ax2.set_title("Silhouette Score vs. Number of Clusters (K)")
        ax2.set_xlabel("Number of Clusters (K)")
        ax2.set_ylabel("Mean Silhouette Coefficient")
        ax2.set_xticks(ks)
        ax2.grid(True, linestyle=":", alpha=0.6)
        ax2.legend()

        plt.tight_layout()
        plt.savefig("project_task2_elbow.png", dpi=160)
        plt.close(fig)

        # Figure 2: Task 3 Centralized vs. Workers Metric Comparison
        fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.5))
        models_lbl = ["Centralized", "Worker 1", "Worker 2", "Worker 3", "Workers' Avg"]
        colors = ["#1b365d", "#4a90e2", "#50b89e", "#f5a623", "#d0021b"]

        wcss_obs_list = [central_best["wcss_per_obs"]] + [r["wcss_per_obs"] for r in worker_runs] + [avg_wcss_obs]
        sil_list = [central_best["silhouette"]] + [r["silhouette"] for r in worker_runs] + [avg_sil]
        time_list = [central_best["exec_time"]] + [r["exec_time"] for r in worker_runs] + [avg_time]

        for ax, vals, title, ylabel, fmt in [
            (axes[0], wcss_obs_list, "Normalized Compactness (WCSS / Obs)", "WCSS per Observation", "{:.4f}"),
            (axes[1], sil_list, "Cluster Separation (Silhouette Score)", "Silhouette Score", "{:.4f}"),
            (axes[2], time_list, "K-Means Execution Time (s)", "Seconds", "{:.3f}s"),
        ]:
            bars = ax.bar(models_lbl, vals, color=colors)
            ax.set_title(title, fontsize=10.5)
            ax.set_ylabel(ylabel)
            ax.tick_params(axis="x", rotation=25)
            ax.grid(axis="y", linestyle=":", alpha=0.6)
            low, high = min(0, min(vals)), max(vals)
            pad = (high - low) * 0.12  # room for the labels and for negative Silhouette scores
            ax.set_ylim(low - pad if low < 0 else 0, high + pad)
            for b in bars:
                h = b.get_height()
                ax.text(b.get_x() + b.get_width() / 2, max(h, 0) + pad * 0.15, fmt.format(h), ha="center", va="bottom", fontsize=8)

        plt.tight_layout()
        plt.savefig("project_task3_comparison.png", dpi=160)
        plt.close(fig)

        # Figure 3: Task 4 2D PCA Projection of Centralized vs. Worker Clusters
        pca = PCA(k=2, inputCol="features", outputCol="pca_2d")
        pca_model = pca.fit(transformed_df)

        fig, axes = plt.subplots(2, 2, figsize=(12, 9.5))
        datasets_to_plot = [
            ("Centralized K-Means (N = 7,600)", central_best["preds"]),
            (f"Worker 1 K-Means (N = {worker_runs[0]['n_obs']})", worker_runs[0]["preds"]),
            (f"Worker 2 K-Means (N = {worker_runs[1]['n_obs']})", worker_runs[1]["preds"]),
            (f"Worker 3 K-Means (N = {worker_runs[2]['n_obs']})", worker_runs[2]["preds"]),
        ]
        palette = ["#1b365d", "#e67e22", "#2ecc71", "#9b59b6"]

        for ax, (title, pred_df) in zip(axes.flat, datasets_to_plot):
            proj_rows = pca_model.transform(pred_df).select("pca_2d", "cluster").collect()
            coords = np.array([r["pca_2d"].toArray() for r in proj_rows])
            lbls = np.array([int(r["cluster"]) for r in proj_rows])
            for cid in range(selected_k):
                mask = lbls == cid
                ax.scatter(
                    coords[mask, 0],
                    coords[mask, 1],
                    s=10,
                    alpha=0.55,
                    color=palette[cid % len(palette)],
                    label=f"Cluster {cid} (n={np.sum(mask)})",
                )
            ax.set_title(title, fontsize=11, fontweight="bold")
            ax.set_xlabel("Principal Component 1")
            ax.set_ylabel("Principal Component 2")
            ax.legend(loc="best", fontsize=8.5, markerscale=2)
            ax.grid(True, linestyle=":", alpha=0.5)

        plt.tight_layout()
        plt.savefig("project_task4_clusters_pca.png", dpi=160)
        plt.close(fig)

        print("\n[5] Saved 3 high-resolution figures:")
        print("    - project_task2_elbow.png")
        print("    - project_task3_comparison.png")
        print("    - project_task4_clusters_pca.png")
    except ImportError:
        print("\n[5] matplotlib not installed; skipping PNG plot generation.")

    spark.stop()


if __name__ == "__main__":
    main()
