"""
CASCADE — ETL Pipeline
Raw Alibaba MSCallGraph CSV → Cleaned + Diversity-Sampled Natural Language Chunks

Pipeline:
  1. Explicit schema enforcement (no inferSchema)
  2. Null/malformed row filtering
  3. Composite-key deduplication (traceid + rpc_id)
  4. Parent-child rpc_id parsing
  5. Slow-call flagging (rt > 3x avg for that um→dm pair)
  6. Stratified diversity sampling (cap per service pair)
  7. Natural language chunk generation
  8. Parquet output (out/chunks, out/edges, out/signatures)

Dataset: Alibaba cluster-trace-microservices-v2022 MSCallGraph
Author: CASCADE Project
"""

from pyspark.sql import SparkSession, functions as F
from pyspark.sql.types import StructType, StructField, StringType, DoubleType, LongType
from pyspark.sql.window import Window

spark = (SparkSession.builder
         .appName("cascade-etl")
         .master("local[*]")
         .config("spark.driver.memory", "24g")
         .config("spark.sql.shuffle.partitions", "128")
         .getOrCreate())

spark.sparkContext.setLogLevel("WARN")

# ── 1. Schema Enforcement ────────────────────────────────────────────────────
# Never use inferSchema on this dataset — it's slow and breaks on NAN rows
schema = StructType([
    StructField("timestamp",    LongType()),
    StructField("traceid",      StringType()),
    StructField("service",      StringType()),
    StructField("rpc_id",       StringType()),
    StructField("rpctype",      StringType()),
    StructField("um",           StringType()),
    StructField("uminstanceid", StringType()),
    StructField("interface",    StringType()),
    StructField("dm",           StringType()),
    StructField("dminstanceid", StringType()),
    StructField("rt",           DoubleType()),
])

df = (spark.read
      .option("header", True)
      .schema(schema)
      .csv("data/CallGraph/*.csv"))
print(f"raw rows: {df.count()}")

# ── 2. Clean: drop nulls and known malformed service name tokens ─────────────
bad = ["", "(?)", "NAN", "nan"]
clean = (df
         .filter(F.col("um").isNotNull() & F.col("dm").isNotNull() & F.col("rt").isNotNull())
         .filter(~F.col("um").isin(bad) & ~F.col("dm").isin(bad)))

# ── 3. Composite-Key Deduplication ───────────────────────────────────────────
# Each RPC call is recorded twice in the dataset (UM side + DM side).
# Dedup by (traceid, rpc_id) keeps exactly one record per unique call.
calls = clean.dropDuplicates(["traceid", "rpc_id"])
print(f"clean unique calls: {calls.count()}")

# ── 4. Parent-Child rpc_id Parsing ───────────────────────────────────────────
# rpc_id encodes call tree position as a dotted string: "0.1.2"
# parent_rpc_id = drop the last segment: "0.1.2" → "0.1"
calls = calls.withColumn(
    "parent_rpc_id",
    F.when(F.col("rpc_id").contains("."),
           F.regexp_replace("rpc_id", r"\.[^.]*$", ""))
     .otherwise(F.lit(None)))

# ── 5. Slow-Call Flagging ─────────────────────────────────────────────────────
# Flag calls where rt > 3x the average rt for that (um, dm) pair.
# These are anomaly signals — always preserved in sampling.
avg_window = Window.partitionBy("um", "dm")
calls = calls.withColumn("avg_rt", F.avg("rt").over(avg_window))
calls = calls.withColumn("is_slow", F.col("rt") > 3 * F.col("avg_rt"))

# ── 6. Stratified Diversity Sampling ─────────────────────────────────────────
# Problem: high-frequency pairs (e.g. load balancer → auth) have millions of
# near-identical calls. Embedding all of them floods the vector space with
# redundant representations and buries rare failure signals.
#
# Solution: rank calls within each (um, dm, rpctype) group —
#   slow calls ranked first (always preserved),
#   then by timestamp (temporal spread).
# Cap each group at 1000 rows → ~4.1M diverse vectors total.
rank_window = Window.partitionBy("um", "dm", "rpctype").orderBy(
    F.col("is_slow").desc(), F.col("timestamp"))
calls = calls.withColumn("rank", F.row_number().over(rank_window))
sampled = calls.filter(F.col("rank") <= 1000)
print(f"sampled calls: {sampled.count()}")

# ── 7. Natural Language Chunk Generation ──────────────────────────────────────
# Convert each structured row into a short natural language sentence.
# Each record is already an atomic unit of information (one RPC interaction),
# so we embed directly without chunking.
# Average output: ~164 characters / ~24 words per chunk.
sampled = sampled.withColumn(
    "chunk",
    F.concat_ws(" ",
        F.lit("Service"), F.col("um"),
        F.lit("called"), F.col("dm"),
        F.lit("via"), F.col("rpctype"),
        F.lit("on interface"), F.col("interface"),
        F.lit("with response time"), F.col("rt").cast("string"),
        F.lit("ms, trace"), F.col("traceid"),
        F.lit("call position"), F.col("rpc_id"),
        F.lit("parent"), F.col("parent_rpc_id"),
        F.lit("slow call:"), F.col("is_slow").cast("string")))

# ── 8. Write Outputs ──────────────────────────────────────────────────────────
sampled.select(
    "um", "dm", "rpctype", "interface",
    "rt", "traceid", "rpc_id", "parent_rpc_id",
    "is_slow", "chunk"
).write.mode("overwrite").parquet("out/chunks")
print(f"chunks written: {sampled.count()}")

# Edge weights for the service dependency graph
edges = (calls.groupBy("um", "dm")
         .agg(F.count("*").alias("call_count"),
              F.round(F.avg("rt"), 2).alias("avg_rt"),
              F.round(F.expr("percentile_approx(rt, 0.99)"), 2).alias("p99_rt")))
edges.write.mode("overwrite").parquet("out/edges")

# Per-service topology signatures (upstream + downstream neighbors)
down = (edges.groupBy("um")
        .agg(F.concat_ws(",", F.collect_list("dm")).alias("downstream"))
        .withColumnRenamed("um", "service"))
up = (edges.groupBy("dm")
      .agg(F.concat_ws(",", F.collect_list("um")).alias("upstream"))
      .withColumnRenamed("dm", "service"))
services = (down.join(up, "service", "outer")
            .fillna({"downstream": "", "upstream": ""})
            .withColumn("signature",
                F.concat_ws(" ",
                    F.lit("Service"), F.col("service"),
                    F.lit("| downstream callees:"), F.col("downstream"),
                    F.lit("| upstream callers:"), F.col("upstream"))))
services.write.mode("overwrite").parquet("out/signatures")
print(f"services indexed: {services.count()}")

spark.stop()
