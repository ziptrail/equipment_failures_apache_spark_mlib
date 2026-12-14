import time, os, json
import pyspark.sql.functions as F
from pyspark.sql import SparkSession, Window
from pyspark.ml.feature import StringIndexer
from config import *

def get_spark():
    spark = (SparkSession.builder
             .master(MASTER)
             .appName("AzurePdM-Features")
             .config("spark.sql.shuffle.partitions", "8")
             .config("spark.driver.memory", "4g")
             .config("spark.hadoop.fs.defaultFS", "file:///") # <--- ВАЖНО
             .getOrCreate())
    spark.sparkContext.setLogLevel("WARN")
    return spark

def load_telemetry(spark):
    return (spark.read.option("header", True).option("inferSchema", True)
            .csv(TELEMETRY_CSV).withColumn(TIME_COL, F.to_timestamp(TIME_COL))
            .withColumn(ID_COL, F.col(ID_COL).cast("int")))

def load_failures(spark):
    return (spark.read.option("header", True).option("inferSchema", True)
            .csv(FAILURES_CSV).withColumn("failure_ts", F.to_timestamp(TIME_COL))
            .withColumn(ID_COL, F.col(ID_COL).cast("int")).select(ID_COL, "failure_ts"))

def load_errors(spark):
    return (spark.read.option("header", True).option("inferSchema", True)
            .csv(ERRORS_CSV).withColumn("error_ts", F.to_timestamp(TIME_COL))
            .withColumn(ID_COL, F.col(ID_COL).cast("int")).select(ID_COL, "error_ts", ERROR_COL))

def load_maint(spark):
    return (spark.read.option("header", True).option("inferSchema", True)
            .csv(MAINT_CSV).withColumn("maint_ts", F.to_timestamp(TIME_COL))
            .withColumn(ID_COL, F.col(ID_COL).cast("int")).select(ID_COL, "maint_ts"))

def load_machines(spark):
    return (spark.read.option("header", True).option("inferSchema", True)
            .csv(MACHINES_CSV).withColumn(ID_COL, F.col(ID_COL).cast("int")))

def label_failures(tele, fails, horizon_seconds):
    tele_ev = (tele.select(ID_COL, F.col(TIME_COL).alias("event_ts")).withColumn("failure_ts", F.lit(None).cast("timestamp")).withColumn("is_failure", F.lit(0)))
    fail_ev = (fails.select(ID_COL, F.col("failure_ts").alias("event_ts"), "failure_ts").withColumn("is_failure", F.lit(1)))
    events = tele_ev.unionByName(fail_ev)
    w = (Window.partitionBy(ID_COL).orderBy("event_ts", F.col("is_failure").desc()).rowsBetween(1, Window.unboundedFollowing))
    events = events.withColumn("next_failure_ts", F.first("failure_ts", ignorenulls=True).over(w))
    tele_next = (events.filter(F.col("is_failure") == 0).select(ID_COL, F.col("event_ts").alias(TIME_COL), "next_failure_ts"))
    tele = tele.join(tele_next, on=[ID_COL, TIME_COL], how="left")
    tele = tele.withColumn(LABEL_COL, F.when(F.col("next_failure_ts").isNotNull() & (F.col("next_failure_ts") <= F.col(TIME_COL) + F.expr(f"INTERVAL {horizon_seconds} SECONDS")), 1).otherwise(0))
    return tele.drop("next_failure_ts")

def add_error_features(tele, errors, windows):
    error_ids = [r[0] for r in errors.select(ERROR_COL).distinct().collect()]
    for w in windows:
        joined = (tele.join(F.broadcast(errors), on=ID_COL, how="left").filter((F.col("error_ts") <= F.col(TIME_COL)) & (F.col("error_ts") > F.col(TIME_COL) - F.expr(f"INTERVAL {w} SECONDS"))))
        aggs = [F.sum(F.when(F.col(ERROR_COL) == e, 1).otherwise(0)).alias(f"err_{e}_{w}") for e in error_ids]
        counts = joined.groupBy("row_id").agg(*aggs)
        tele = tele.join(counts, on="row_id", how="left").fillna(0, subset=[f"err_{e}_{w}" for e in error_ids])
    return tele, error_ids

def add_maint_feature(tele, maint):
    joined = (tele.join(F.broadcast(maint), on=ID_COL, how="left").filter(F.col("maint_ts") <= F.col(TIME_COL)))
    last = joined.groupBy("row_id").agg(F.max("maint_ts").alias("last_maint_ts"))
    tele = (tele.join(last, on="row_id", how="left").withColumn("hours_since_maint", (F.col(TIME_COL).cast("long") - F.col("last_maint_ts").cast("long")) / 3600.0))
    return tele.fillna({"hours_since_maint": 24 * 365.0})

def add_static_features(tele, machines):
    m = machines.select(ID_COL, STATIC_CAT_COL, STATIC_NUM_COL)
    tele = tele.join(F.broadcast(m), on=ID_COL, how="left")
    indexer = StringIndexer(inputCol=STATIC_CAT_COL, outputCol=f"{STATIC_CAT_COL}_idx", handleInvalid="keep")
    return indexer.fit(tele).transform(tele)

def add_window_features(tele, sensor_cols, windows):
    order_w = Window.partitionBy(ID_COL).orderBy("ts_seconds")
    for w in windows:
        range_w = Window.partitionBy(ID_COL).orderBy("ts_seconds").rangeBetween(-w, -1)
        for c in sensor_cols:
            tele = (tele
                    .withColumn(f"{c}_mean_{w}", F.mean(c).over(range_w))
                    .withColumn(f"{c}_max_{w}", F.max(c).over(range_w))
                    .withColumn(f"{c}_std_{w}", F.coalesce(F.stddev(c).over(range_w), F.lit(0.0)))
                    .withColumn(f"{c}_delta_{w}", F.coalesce(F.col(c) - F.lag(c).over(order_w), F.lit(0.0))))
    return tele

def build_feature_list(sensor_cols, windows, include_errors, error_ids, include_maint):
    cols = []
    for w in windows:
        for c in sensor_cols:
            cols += [f"{c}_mean_{w}", f"{c}_max_{w}", f"{c}_std_{w}", f"{c}_delta_{w}"]
    if include_errors:
        for w in windows:
            for e in error_ids:
                cols.append(f"err_{e}_{w}")
    if include_maint: cols.append("hours_since_maint")
    cols.append(f"{STATIC_CAT_COL}_idx")
    cols.append(STATIC_NUM_COL)
    return cols

def main():
    spark = get_spark()
    t_start = time.time()
    def step(msg): print(f"[{time.time()-t_start:6.1f}s] {msg}", flush=True)

    step("загрузка телеметрии и отказов")
    tele, fails = load_telemetry(spark), load_failures(spark)

    step("разметка отказов...")
    tele = label_failures(tele, fails, HORIZON_SECONDS).withColumn("row_id", F.monotonically_increasing_id()).cache()
    step(f"  размечено строк: {tele.count()}")

    error_ids = []
    if INCLUDE_ERROR_FEATURES:
        step("добавление фич по ошибкам...")
        tele, error_ids = add_error_features(tele, load_errors(spark), WINDOWS)
        step(f"  id ошибок: {error_ids}")

    if INCLUDE_MAINT_FEATURE:
        step("добавление фичи обслуживания...")
        tele = add_maint_feature(tele, load_maint(spark))

    step("добавление статических фич...")
    tele = add_static_features(tele, load_machines(spark))
    tele = tele.withColumn("ts_seconds", F.col(TIME_COL).cast("long"))

    step("добавление оконных фич...")
    tele = add_window_features(tele, SENSOR_COLS, WINDOWS)

    feature_cols = build_feature_list(SENSOR_COLS, WINDOWS, INCLUDE_ERROR_FEATURES, error_ids, INCLUDE_MAINT_FEATURE)

    step(f"dropna по {len(feature_cols)} фичам...")
    tele = tele.dropna(subset=feature_cols + [LABEL_COL]).cache()
    n = tele.count()
    step(f"  строк после dropna: {n}")

    if n == 0: raise RuntimeError("Все строки удалены на шаге dropna.")

    os.makedirs(PROCESSED_DIR, exist_ok=True)
    out_path = f"{PROCESSED_DIR}/features.parquet"
    step(f"сохранение фич -> {out_path}")
    (tele.select([ID_COL, TIME_COL, "ts_seconds", LABEL_COL] + feature_cols).write.mode("overwrite").parquet(out_path))

    with open(f"{PROCESSED_DIR}/feature_cols.json", "w") as f:
        json.dump(feature_cols, f, indent=2)

    step(f"сохранено {n} строк, {len(feature_cols)} фич")
    step("ГОТОВО")
    spark.stop()

if __name__ == "__main__":
    main()