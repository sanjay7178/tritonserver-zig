# Scheduler test backend

This CPU backend echoes INT32 `IN0` as `OUT0`. Request `BATCH_INFO` to get
one INT64 row per sample containing `[execution_id, total_samples, execute_request_count]`.
With native dynamic batching disabled, tests submit distinct single-sample
requests. A shared execution ID, total sample count above one, and execute
request count of one show that the Zig scheduler combined those submissions.

The `phase4_multi` model also echoes `IN1` as `OUT1`. The tests use distinct
inputs and request outputs by name to check batching and response splitting.

The tests also exercise error handling and timing.

- A leading `INT32_MIN` in `IN0` returns an asynchronous invalid-argument error.
- A leading `INT32_MAX` in `IN0` delays execution by one second so tests can
  fill the queue or start shutdown while the worker is busy.
- The `phase4_malformed` model adds one to the leading dimension of `OUT0`.
  The scheduler must reject the response when splitting it across requests.
