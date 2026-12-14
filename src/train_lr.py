import time
import json
import os
import pyspark.sql.functions as F
from pyspark.sql import SparkSession
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.classification import LogisticRegression
from pyspark.ml.evaluation import BinaryClassificationEvaluator
from pyspark.ml.functions import vector_to_array
from config import *

MODEL_NAME = "LogisticRegression"


def get_spark():
    spark = (SparkSession.builder
             .master(MASTER)
             .appName(f"AzurePdM-{MODEL_NAME}")
             .config("spark.sql.shuffle.partitions", "8")
             .config("spark.driver.memory", "4g")
             .config("spark.hadoop.fs.defaultFS", "file:///")
             .getOrCreate())
    spark.sparkContext.setLogLevel("WARN")
    return spark


def add_class_weight(df, label_col):
    pos = df.filter(F.col(label_col) == 1).count()
    neg = df.filter(F.col(label_col) == 0).count()
    w_pos = neg / pos if pos else 1.0
    print(f"  положительных={pos}, отрицательных={neg}, вес={w_pos:.2f}", flush=True)
    return df.withColumn("class_weight",
                         F.when(F.col(label_col) == 1, F.lit(w_pos)).otherwise(F.lit(1.0)))


def time_split(df, time_col, train_fraction, horizon_seconds):
    q = df.approxQuantile(time_col, [train_fraction], 0.01)
    if not q:
        raise ValueError(f"Невозможно разбить: '{time_col}' полностью NULL или DataFrame пуст.")
    split_ts = q[0]
    train = df.filter(F.col(time_col) <= split_ts - horizon_seconds)
    test  = df.filter(F.col(time_col) >  split_ts)
    print(f"  split_ts={split_ts}, train={train.count()}, test={test.count()}", flush=True)
    return train, test


def confusion_metrics(pred, label_col, pred_col="prediction"):
    tp = pred.filter((F.col(label_col) == 1) & (F.col(pred_col) == 1)).count()
    fp = pred.filter((F.col(label_col) == 0) & (F.col(pred_col) == 1)).count()
    fn = pred.filter((F.col(label_col) == 1) & (F.col(pred_col) == 0)).count()
    tn = pred.filter((F.col(label_col) == 0) & (F.col(pred_col) == 0)).count()
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall    = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return dict(tp=tp, fp=fp, fn=fn, tn=tn, precision=precision, recall=recall, f1=f1)


def threshold_table(pred, label_col, thresholds=(0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9)):
    rows = []
    if "prob_1" not in pred.columns:
        pred = pred.withColumn("prob_1", vector_to_array(F.col("probability"))[1])
    for t in thresholds:
        p = pred.withColumn("pred_t", F.when(F.col("prob_1") >= t, 1).otherwise(0))
        m = confusion_metrics(p, label_col, pred_col="pred_t")
        m["threshold"] = t
        rows.append(m)
    return rows


def main():
    spark = get_spark()
    t_start = time.time()

    def step(msg):
        print(f"[{time.time()-t_start:6.1f}s] {msg}", flush=True)

    os.makedirs(FIG_DIR, exist_ok=True)
    os.makedirs(MODEL_DIR, exist_ok=True)

    step("загрузка фич")
    tele = spark.read.parquet(f"{PROCESSED_DIR}/features.parquet")
    with open(f"{PROCESSED_DIR}/feature_cols.json") as f:
        feature_cols = json.load(f)
    step(f"  строк={tele.count()}, фич={len(feature_cols)}")

    step("разбиение по времени...")
    train, test = time_split(tele, "ts_seconds", TRAIN_FRACTION, HORIZON_SECONDS)

    step("добавление весов классов...")
    train = add_class_weight(train, LABEL_COL)

    step("сборка векторов + кэширование...")
    assembler = VectorAssembler(inputCols=feature_cols, outputCol="features", handleInvalid="skip")
    train_v = assembler.transform(train).cache()
    test_v  = assembler.transform(test).cache()
    step(f"  train_v={train_v.count()}, test_v={test_v.count()}")

    step(f"обучение {MODEL_NAME}...")
    t = time.time()
    fitted = LogisticRegression(
        featuresCol="features", labelCol=LABEL_COL,
        weightCol="class_weight", maxIter=LR_MAX_ITER
    ).fit(train_v)
    train_time = time.time() - t
    step(f"  обучено за {train_time:.1f}с")

    step(f"сохранение модели {MODEL_NAME}...")
    fitted.write().overwrite().save(f"{MODEL_DIR}/{MODEL_NAME}")

    step(f"предсказание {MODEL_NAME}...")
    pred = fitted.transform(test_v)
    pred = pred.withColumn("prob_1", vector_to_array(F.col("probability"))[1])
    pred = pred.cache()
    pred.count()

    m   = confusion_metrics(pred, LABEL_COL)
    auc = BinaryClassificationEvaluator(
        labelCol=LABEL_COL, rawPredictionCol="rawPrediction", metricName="areaUnderROC"
    ).evaluate(pred)
    
    print(f"  {MODEL_NAME}: AUC={auc:.3f} | {m}", flush=True)

    step(f"перебор порогов для {MODEL_NAME}...")
    thr_rows = threshold_table(pred, LABEL_COL)

    step(f"запись CSV для {MODEL_NAME}...")
    import pandas as pd
    
    (pred.select(ID_COL, F.col(TIME_COL).cast("string"), LABEL_COL, "prob_1", "prediction")
     .toPandas()
     .to_csv(f"{FIG_DIR}/test_predictions_{MODEL_NAME}.csv", index=False))
     
    pd.DataFrame([{**m, "model": MODEL_NAME, "auc": auc, "train_time_s": train_time}]) \
      .to_csv(f"{FIG_DIR}/metrics_{MODEL_NAME}.csv", index=False)
      
    pd.DataFrame(thr_rows).assign(model=MODEL_NAME) \
      .to_csv(f"{FIG_DIR}/thresholds_{MODEL_NAME}.csv", index=False)

    step("извлечение коэффициентов...")
    coef = pd.DataFrame({"feature": feature_cols, "coef": fitted.coefficients.toArray()})
    coef["abs_coef"] = coef["coef"].abs()
    coef.sort_values("abs_coef", ascending=False).to_csv(f"{FIG_DIR}/lr_coefficients.csv", index=False)

    pred.unpersist()
    train_v.unpersist()
    test_v.unpersist()
    
    step(f"{MODEL_NAME} ГОТОВО")
    spark.stop()


if __name__ == "__main__":
    main()
