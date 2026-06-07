-- observability/flink_job.sql
--
-- Apache Flink SQL aggregation job for per-node latency metrics.
--
-- This job consumes the cdrca_tool_audit_log DynamoDB stream (via Kinesis
-- Data Streams) and writes 1-minute aggregates to a CloudWatch Metrics
-- Streams sink.  Deploy via AWS Managed Service for Apache Flink (formerly
-- Kinesis Data Analytics).
--
-- Deployment:
--   1. Enable DynamoDB Streams on cdrca_tool_audit_log (NEW_AND_OLD_IMAGES).
--   2. Create a Kinesis Data Stream "cdrca-audit-stream" and wire it as the
--      DynamoDB stream target via an EventBridge Pipe.
--   3. Create a Managed Apache Flink application and paste this SQL.
--   4. Set the sink's CloudWatch namespace to "CDRCA/ToolLatency".

-- ── Source: Kinesis stream carrying DynamoDB change records ─────────────────
CREATE TABLE tool_audit_stream (
    thread_id       VARCHAR,
    tool_call_id    VARCHAR,
    tool_name       VARCHAR,
    status          VARCHAR,
    duration_ms     BIGINT,
    started_at      VARCHAR,        -- ISO-8601 string from DDB
    completed_at    VARCHAR,
    prompt_version  VARCHAR,
    event_time      AS TO_TIMESTAMP(started_at, 'yyyy-MM-dd''T''HH:mm:ss.SSSSSSXXX'),
    WATERMARK FOR event_time AS event_time - INTERVAL '30' SECOND
) WITH (
    'connector' = 'kinesis',
    'stream'    = 'cdrca-audit-stream',
    'aws.region' = 'us-east-1',
    'format'    = 'json',
    'json.timestamp-format.standard' = 'ISO-8601'
);

-- ── Per-tool 1-minute latency aggregates ────────────────────────────────────
CREATE TABLE tool_latency_1m (
    window_start    TIMESTAMP(3),
    window_end      TIMESTAMP(3),
    tool_name       VARCHAR,
    prompt_version  VARCHAR,
    status          VARCHAR,
    call_count      BIGINT,
    avg_duration_ms DOUBLE,
    p95_duration_ms DOUBLE,
    PRIMARY KEY (window_start, tool_name, prompt_version, status) NOT ENFORCED
) WITH (
    'connector'   = 'upsert-kafka',
    'topic'       = 'cdrca-tool-latency-1m',
    'properties.bootstrap.servers' = 'kafka:9092',
    'key.format'  = 'json',
    'value.format' = 'json'
);

INSERT INTO tool_latency_1m
SELECT
    TUMBLE_START(event_time, INTERVAL '1' MINUTE)   AS window_start,
    TUMBLE_END(event_time, INTERVAL '1' MINUTE)     AS window_end,
    tool_name,
    prompt_version,
    status,
    COUNT(*)                                         AS call_count,
    AVG(CAST(duration_ms AS DOUBLE))                 AS avg_duration_ms,
    -- Approximate P95 via percentile_approx (Flink built-in)
    PERCENTILE_APPROX(CAST(duration_ms AS DOUBLE), 0.95) AS p95_duration_ms
FROM tool_audit_stream
WHERE status IN ('SUCCESS', 'FAILURE', 'TIMEOUT')
  AND duration_ms IS NOT NULL
GROUP BY
    TUMBLE(event_time, INTERVAL '1' MINUTE),
    tool_name,
    prompt_version,
    status;
