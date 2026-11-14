# `sirius::ffi` additions for a QueryAccel backend

Additions to the embedder FFI (`include/sirius/ffi.hpp`, `src/sirius_ffi.cpp`) that let a
backend implement the QueryAccel API (`QueryAccelApi.h`) on top of Sirius. Everything here is
additive: every pre-existing declaration keeps its signature and behavior.

Headers:

- `<sirius/ffi.hpp>` - no cudf/rmm/Arrow includes; device-side objects cross as addresses.
- `<sirius/ffi_device.hpp>` (new, header-only) - typed wrappers for embedders that already
  build against libcudf/rmm: `device_resource()`, `table_view()`, `make_device_batch()`.

Tests: `test/cpp/exec/test_sirius_ffi_queryaccel.cpp`, tag `[ffi_queryaccel]`.

## Status

| # | Item | Status | QueryAccel API it backs |
|---|------|--------|-------------------------|
| 1a | Host allocator callbacks | Implemented for the host pools, the embedded DuckDB and exported Arrow result buffers; other host allocations are not covered (list below) | `AccelInitParams::m_allocator` (`HostMemAllocator`) |
| 1b | Per-GPU device resource + device/host statistics | Implemented | device buffers from the shared pool, `DumpLeaks` |
| 2 | Prepared, re-executable fragments | Implemented; physical planning is repeated per run (a Sirius physical plan is single-use), logical planning is done once when the plan can be copied | `CreateQueryPlan_GPU` once, `CreateRuntime`/`Execute` many times |
| 3 | Binary Substrait | Already present (`execute_substrait`, `Fragment::build`); added `PreparedFragment::prepare`; now tested end to end | `CreateQueryPlan_GPU(substraitBytes, size)` |
| 4 | Device-side results and inputs | Implemented (`DeviceBatch`, cudf view, Arrow C Device Data both ways) | `BufferBasedResult::GetBuffers`, `CreateResultBufferSource` |
| 5 | Parquet row-group selection | Implemented per file path; column subset comes from the plan's projection; one selection per path per plan | `CreateParquetFileSource(path, column, rowgroupOrdinals)` |
| 6 | Error classification | Implemented as `classify_current_exception()`; exception types unchanged | `AccelException::Reason` |
| 7 | Cache/memory control, leak report, cancel | Implemented: `clear_caches`, `trim_device_pools`, `leak_report`, `cancel` (cooperative) | `ClearCaches`, `ClearCUDACaches`, `DumpLeaks` |

Details, limits and what is not verified are under each item.

## 1a. Host allocator

```cpp
struct HostAllocator {
  void* ctx{nullptr};
  void* (*allocate)(void* ctx, std::size_t bytes, std::size_t alignment) noexcept {nullptr};
  void (*deallocate)(void* ctx, void* pointer, std::size_t alignment) noexcept {nullptr};
  bool is_set() const noexcept;
};

struct ContextOptions {
  std::string config_path;        // empty = built-in defaults
  std::vector<int> gpu_ids;       // empty = what the config selects
  HostAllocator host_allocator;   // unset = Sirius's own allocators
  bool pin_host_pools{true};      // cudaHostRegister each host pool
};

std::unique_ptr<Context> make_context_with_options(const ContextOptions& options);

struct HostAllocatorStats {
  std::uint64_t outstanding_allocations, outstanding_bytes, peak_bytes,
                total_allocations, failed_allocations, unpinned_pools;
};
HostAllocatorStats Context::host_allocator_stats() const;
```

The callbacks have the shape of `QueryAccel::HostMemAllocator::Allocate/Deallocate` (the
backend passes the allocator object as `ctx`). `allocate` may return null (out of memory);
neither callback may throw; both must be thread-safe (pool growth and DuckDB allocate from
engine threads). `alignment` is a power of two; `deallocate` receives the alignment the block
was allocated with.

**Lifetime:** `ctx` and the callbacks must stay valid until the `Context` is destroyed *and*
every Arrow stream/array exported from it has been released. A result stream keeps the embedded
DuckDB alive, and DuckDB frees its memory through the callbacks when the stream is released.

### What goes through the allocator

| Allocation | Plug point | Size / alignment |
|------------|-----------|------------------|
| Host memory pools of the HOST tier (`cucascade::fixed_size_host_memory_resource`, one per host memory space): spilled batches, scan read buffers, host staging of results, and the small-buffer slabs Sirius gives cuDF as its pinned host resource (they are carved from pool blocks) | upstream resource factory of each `host_memory_space_config` (`SiriusContext::set_host_upstream_factory`) | one allocation per pool: `pool_size * block_size` bytes (`memory.host` in the YAML), page-aligned. `initial_number_pools` at bring-up, more on demand up to the capacity |
| The embedded DuckDB instance (`DBConfig::allocator`): binder/optimizer scratch, and the materialized result a result fragment holds until it is exported | `duckdb::Allocator` of the private instance | DuckDB's sizes, alignment 16 |
| Buffers of every `ArrowArray` produced by `Fragment::result_to_arrow` and `Context::execute_substrait[_json]` | each batch DuckDB produces is deep-copied into allocator buffers and the original is freed | exact buffer sizes, alignment 64 |

Each pool allocation is registered with CUDA (`cudaHostRegister`, portable + mapped), so the
pools are page-locked exactly like the ones Sirius allocates itself. If registration fails the
pool is used unpinned, a warning is logged, and `HostAllocatorStats::unpinned_pools` counts it.
`pin_host_pools = false` skips registration (every pool is then counted as unpinned).

### What does NOT go through the allocator

- C++ objects of the engine (`operator new`): plans, operators, task queues, metadata.
- Thread stacks, CUDA driver/context memory, cuDF/kvikIO internal host allocations that do not
  use cuDF's pinned resource.
- Slab requests above cuDF's pinned threshold that Sirius's slab allocator serves with
  `cudaHostAlloc` directly (`small_pinned_host_memory_resource` fallback).
- DuckDB allocations that use `Allocator::DefaultAllocator()` instead of the instance allocator
  (some of its internals do); the transient `malloc` buffers of DuckDB's Arrow appender (freed
  as soon as the batch is copied); the `ArrowSchema` structs.
- Arrow result batches whose layout the copier does not know (dictionary-encoded, union,
  run-end-encoded, string-view/binary-view columns): such a batch keeps DuckDB's `malloc`
  buffers. Fixed-width, boolean, decimal, date/time/timestamp/interval, utf8/large_utf8,
  binary/large_binary, struct, list/large_list/fixed-size-list and map are copied.
- Host Arrow *inputs* (`push_arrow`): those buffers are the embedder's already.
- Device memory (see 1b).

### Failure

`allocate` returning null:

- for a host pool: `rmm::out_of_memory`-derived exception, classified `kHostOutOfMemory`
  (during bring-up `make_context_with_options` throws and no Context is left behind);
- inside DuckDB: DuckDB's out-of-memory exception, classified `kHostOutOfMemory`;
- for an Arrow result buffer: `get_next` returns `ENOMEM` and `get_last_error` returns a text
  containing `sirius host allocator`.

## 1b. Device resource and statistics

```cpp
struct MemoryStats { std::uint64_t current_bytes, peak_bytes, limit_bytes, reserved_bytes; };

MemoryStats    Context::device_memory_stats(int gpu_id) const;   // throws std::invalid_argument
MemoryStats    Context::host_memory_stats() const;               // summed over host spaces
std::uintptr_t Context::device_resource_addr(int gpu_id) const;  // &rmm::device_async_resource_ref

// <sirius/ffi_device.hpp>
rmm::device_async_resource_ref device_resource(const Context&, int gpu_id);
```

`device_resource()` is Sirius's own per-GPU resource (the reservation-aware adaptor over the
CUDA async pool) - the one its operators allocate from. Allocations the embedder makes through
it come out of the same byte budget (`memory.gpu` limit), are counted in
`device_memory_stats().current_bytes`, and an allocation beyond the limit throws (classified
`kDeviceOutOfMemory`). Rules:

- the reference is valid while the Context lives; free everything allocated from it before
  destroying the Context;
- allocate with that GPU as the current CUDA device;
- embedder allocations are not covered by an engine reservation, so they compete with running
  queries for the same budget.

`host_memory_stats()`: `current_bytes` is blocks handed out of the host pools (not pool
capacity); `peak_bytes` is the sum of per-space peaks (an upper bound with several NUMA spaces).

All four calls are thread-safe.

## 2. Prepared, re-executable fragments

```cpp
class PreparedFragment {
  // declare_* : same contracts as Fragment's; all throw after prepare()
  void declare_input_column(std::uint64_t stream_id, const std::string& name, const std::string& type);
  void declare_input_sender(std::uint64_t stream_id, std::uint32_t sender_id);
  void declare_input_cardinality(std::uint64_t stream_id, std::uint64_t rows);
  void declare_output(std::uint64_t stream_id);
  void declare_output_broadcast();
  void declare_output_hash_key(std::uint32_t column_index);
  void declare_parquet_row_groups(const std::string& path, const std::vector<std::int32_t>& row_groups);

  void prepare(const std::string& substrait_plan);   // binary Substrait Plan
  void prepare_json(const std::string& json_plan);   // protobuf JSON
  std::unique_ptr<Fragment> new_run();               // an independent, built Fragment
  bool replans() const;
  std::uint64_t run_count() const noexcept;
  std::unique_ptr<std::vector<std::string>> output_names() const;
  std::unique_ptr<std::vector<std::string>> output_types() const;
};
std::unique_ptr<PreparedFragment> make_prepared_fragment(Context& context);

// also new on Fragment:
std::unique_ptr<std::vector<std::string>> Fragment::result_names() const;
std::unique_ptr<std::vector<std::string>> Fragment::result_types() const;
```

Usage: declare, `prepare` once, then per execution `auto run = prepared->new_run();` and use
`run` like any built `Fragment` (`push_arrow` / `push_device` / `relay_from` / `close_input`,
`run()`, then `result_to_arrow()` or `pull_device()`).

- **Independence.** Every run is its own `Fragment` with its own input queues and result.
  Two runs never share bindings; several may be alive at once, be fed and run in any order, or
  be abandoned. Executions on one Context are still serialized (as for any Fragment), so runs
  do not execute concurrently - they wait for each other.
- **What is done once (in `prepare`).** JSON parsing; inspection of the plan's scan inputs;
  Substrait lowering, binding and optimization against the declared schema; and one full
  physical-plan generation that validates the plan, so a plan Sirius cannot run fails in
  `prepare`. A failed `prepare` leaves the object unprepared and may be retried.
- **What is repeated per `new_run`.** A copy of the optimized logical plan (DuckDB
  serialize/deserialize; a parquet read re-binds its file, served from the footer cache) and
  physical plan generation. This is a limit of Sirius as it stands: a physical plan owns its
  per-execution state (`streaming_fragment` moves it into the engine at `run()`), so it
  cannot be reset and re-run.
- **`replans()`.** When DuckDB cannot copy the optimized plan, or a copied plan does not plan,
  `prepare` falls back to lowering the stored plan bytes again on every run and `replans()`
  returns true. `SIRIUS_FFI_PREPARED_REPLAN=1` in the environment forces this mode. In the
  tests every plan was copyable: the stream-input and parquet plans of
  `test_sirius_ffi_queryaccel.cpp`, and all 22 DuckDB-generated TPC-H SF1 plans, each of which
  gave the same rows as a direct `execute_substrait_json` on two consecutive prepared runs
  (`FFI prepared fragments match direct execution on a TPC-H corpus`).
- **Inputs that change between runs.** Object-store snapshots are captured per run. A parquet
  file is re-opened per run; if it changed shape since `prepare`, `new_run` throws.
- **Threading.** Calls on one `PreparedFragment` are internally serialized; `new_run` takes the
  Context's connection lock like `Fragment::build`. The Context must outlive the
  `PreparedFragment` and all its runs.

## 3. Binary Substrait

Serialized `substrait::Plan` bytes are accepted by `Context::execute_substrait`,
`Fragment::build` (both pre-existing) and `PreparedFragment::prepare` (new); the `_json` twins
take protobuf JSON. Nothing else takes a plan. Binary and JSON go through the same lowering
(JSON is parsed and re-serialized first).

## 4. Device-side results and inputs

```cpp
class DeviceBatch {            // one GPU-resident table
  bool empty() const noexcept;                 // true once consumed by push_device
  std::uint64_t num_rows() const;
  std::uint32_t num_columns() const;
  int gpu_id() const;
  std::uint64_t size_bytes() const;
  std::uintptr_t table_view_addr() const;      // &cudf::table_view, borrowed
  void export_arrow_device(std::uintptr_t out_device_array_addr,   // ArrowDeviceArray*
                           std::uintptr_t out_schema_addr,         // ArrowSchema* or 0
                           const std::vector<std::string>& names = {}) const;
};

std::unique_ptr<DeviceBatch> Fragment::pull_device(std::uint64_t stream_id);
void Fragment::push_device(std::uint64_t stream_id, DeviceBatch& batch);
void Fragment::push_arrow_device(std::uint64_t stream_id,
                                 std::uintptr_t device_array_addr,  // ArrowDeviceArray*, taken over
                                 std::uintptr_t schema_addr);       // ArrowSchema*, borrowed
std::unique_ptr<DeviceBatch> make_device_batch_from_table_addr(Context&, std::uintptr_t cudf_table_addr, int gpu_id);

// <sirius/ffi_device.hpp>
cudf::table_view table_view(const DeviceBatch&);
std::unique_ptr<DeviceBatch> make_device_batch(Context&, cudf::table&&, int gpu_id);
```

**Device-side result.** Declare exactly one output stream and no partitioning
(`declare_output(id)`), `build`, `run`, then call `pull_device(id)` until it returns null. Each
`DeviceBatch` is a batch the plan's root produced, still on the GPU. `output_types()` gives the
DuckDB type names; the cuDF carrier types are Sirius's (`BIGINT` -> INT64, `DECIMAL(15,2)` ->
DECIMAL64 scale -2, `VARCHAR` -> STRING, ...).

- `table_view()` - a borrowed `cudf::table_view`; raw device pointers for
  `QueryAccel::ResultBuffer::m_buffer` are `view.column(i).data<T>()`, `.null_mask()`, and the
  strings children. Valid while the handle lives.
- `export_arrow_device()` - Arrow C Device Data Interface (`ARROW_DEVICE_CUDA`, struct array,
  one child per column), produced by `cudf::to_arrow_device`. Zero-copy where cuDF's layout is
  Arrow's (fixed-width, strings, nested); cuDF copies on the device for BOOLEAN (bitmap) and
  decimals follow cuDF's interop mapping. The array shares ownership of the batch: it stays
  valid after the handle is destroyed and is released per the Arrow ABI. May be called several
  times.
- Batch order is the order the sink parked the batches. For a plan whose root is an ORDER BY
  this is the sorted order only as far as Sirius's streaming sink preserves it; not verified.

**Device-side input.**

- `push_device(stream, batch)` - gives a `DeviceBatch` to a declared input stream with no copy
  and no host round trip. It consumes the handle (`batch.empty()` becomes true): the engine now
  owns the data and may spill or consume it. Column count and cuDF types must match the
  stream's declared columns exactly; the batch must be on the fragment's ingest GPU (the lowest
  active GPU). Throws `std::logic_error` while an Arrow device array exported from the batch is
  unreleased. On failure the handle is unchanged.
- `push_arrow_device(stream, array, schema)` - imports an `ArrowDeviceArray` on
  `ARROW_DEVICE_CUDA`. It always takes the array over (the caller's `release` is null on
  return). When every column already has the declared cuDF type the device buffers are used in
  place and the array is released when the engine drops the batch; otherwise decimals of a
  different width/scale are cast and the batch is copied on the device. Nothing goes through
  host memory. The schema is borrowed.
- `make_device_batch(ctx, cudf::table&&, gpu)` - wraps a table the embedder built (ideally from
  `device_resource(ctx, gpu)`, so it is accounted) as a `DeviceBatch`.
- Neither push closes a sender: call `close_input(stream, sender)` when the stream is complete
  (several batches may be pushed first).

**Ownership and lifetime.**

- A pulled `DeviceBatch` is the only owner of its data: the engine never spills or moves it.
- `DeviceBatch` handles and Arrow device arrays exported from them must be destroyed/released
  before the Context is destroyed.
- A `DeviceBatch` is not thread-safe; distinct handles are independent.
- A batch the engine spilled to host while it was parked on the output is converted back to the
  GPU by `pull_device` (code path present, not exercised by a test).

Not done: multi-GPU ingest placement (inputs go to the lowest active GPU, as `push_arrow`
does); a host-allocator-backed *host* copy of a device result (use `result_to_arrow` on a
result fragment for that).

## 5. Parquet row-group selection

```cpp
void Fragment::declare_parquet_row_groups(const std::string& path,
                                          const std::vector<std::int32_t>& row_groups);
// same on PreparedFragment
```

Call before `build()`/`prepare()`. `path` is the local file the plan reads through a
`ReadRel.local_files` item (`uri_file`), as a plain path or any `file:` URI form. `row_groups`
are 0-based ordinals in footer order; they are sorted and deduplicated; an empty list reads no
rows. Last call per path wins.

- The selection is applied in the scan after byte-range ownership and before statistics
  pruning, so pruning still removes row groups inside the selection.
- It applies to **every** scan of that path in the plan (a self-join reads the same row
  groups on both sides). Two reads of one file with different selections in one plan are not
  expressible.
- **Column subset:** the scan reads the columns the plan's `ReadRel` projects; there is no
  separate column list. A backend that binds one `CreateParquetFileSource` per column groups
  them by file and emits the projection in the plan (as it does today).
- Errors: `std::invalid_argument` from the declare call for an empty path or a negative
  ordinal; `build()` throws when no parquet scan of the plan reads the path, or the path is
  remote; `run()` throws when an ordinal is past the file's row-group count. All classify as
  `kInvalidArgument`.
- `Context::execute_substrait*` has no declaration step; use a `Fragment` (a fragment with no
  outputs is the same result path).

Implementation: `sirius::planner::scan_row_groups_state` (per-plan state consumed by the
physical plan generator), `parquet_ingestible_table_info::resolved_file_row_groups`, applied in
`parquet_scan_core`. The selection is part of the scan's input identity.

## 6. Error classification

```cpp
enum class ErrorCategory : std::uint8_t {
  kInternal = 0, kInvalidArgument = 1, kUnsupportedPlan = 2, kDeviceOutOfMemory = 3,
  kHostOutOfMemory = 4, kDeviceError = 5, kCancelled = 6,
};
ErrorCategory classify_current_exception() noexcept;   // call inside a catch block
const char*   error_category_name(ErrorCategory) noexcept;
```

The FFI keeps throwing the exception types it always did (so existing `catch` clauses still
work); the category is obtained in the handler:

```cpp
try { fragment->run(); }
catch (...) { auto category = sirius::ffi::classify_current_exception(); /* map to Reason */ }
```

Suggested mapping to `AccelException::Reason`: `kInvalidArgument` -> `InvalidArgument`,
`kUnsupportedPlan` -> `UnsupportedType`/`UnsupportedEncoding`, `kDeviceOutOfMemory` ->
`OutOfMemory_Device`, `kHostOutOfMemory` -> `OutOfMemory_CPU` (or `OutOfMemory_DeviceHost`),
`kDeviceError` -> `DeviceError`, `kCancelled` -> `Other`, `kInternal` -> `Other`/`Unexpected`.

Rules, in order:

1. By type: the host-allocator exhaustion exception -> host OOM;
   `cucascade::memory::cucascade_out_of_memory` -> device OOM; other `rmm::bad_alloc` -> device
   OOM unless its text names the host pool; `std::bad_alloc` -> host OOM;
   `sirius::not_implemented_exception`, `cudf::data_type_error` -> unsupported plan;
   `cudf::cuda_error`, `rmm::cuda_error`, `cucascade::cuda_error` -> device error;
   `cudf::logic_error`, `rmm::logic_error`, `sirius::internal_exception` -> internal;
   `sirius::invalid_input_exception`, `std::invalid_argument`, `std::out_of_range`,
   `std::overflow_error`, other `std::logic_error` -> invalid argument.
2. By DuckDB error type (DuckDB exceptions and engine failures reported through a
   `QueryResult`): INTERRUPT -> cancelled; OUT_OF_MEMORY -> host OOM; NOT_IMPLEMENTED,
   PERMISSION -> unsupported plan; INVALID_INPUT, BINDER, PARSER, CATALOG, CONVERSION,
   INVALID_TYPE, OUT_OF_RANGE, MISMATCH_TYPE, IO, SYNTAX, PARAMETER_*, SERIALIZATION -> invalid
   argument.
3. By fixed message tokens, for a failure that crossed a task boundary as text
   (`sirius host allocator`, `fixed_size_host_memory_resource`, `cudaErrorMemoryAllocation`,
   `out_of_memory`, `Out of Memory Error`, `CUDA error`, ...).
4. Otherwise `kInternal`.

Limits: an unsupported plan is only reported as `kUnsupportedPlan` when the engine raised a
not-implemented type; planner refusals raised as plain `std::runtime_error` come out as
`kInternal`. Rule 3 is a heuristic. A failure inside an Arrow stream callback (`get_next`)
surfaces as an errno plus `get_last_error` text, not as an exception.

## 7. Cache and memory control, leak report, cancel

```cpp
void          Context::clear_caches();
std::uint64_t Context::trim_device_pools();
LeakReport    Context::leak_report() const;
void          Context::cancel() noexcept;

struct LeakReport {
  std::uint64_t device_bytes, host_bytes, host_baseline_bytes,
                live_fragments, live_device_batches, live_export_bytes;
  std::string text;
  bool clean() const noexcept;   // device_bytes == 0 and no live handle
};
```

- `clear_caches()` (-> `ClearCaches`): drops the scan read cache (cached parquet chunks, their
  file entries and pinned ranges) on every I/O context, under the engine's maintenance slot, so
  it waits for a running execution instead of racing it. Not dropped: the host pools (fixed
  size, never returned to the allocator while the Context lives) and DuckDB's parquet footer
  cache.
- `trim_device_pools()` (-> `ClearCUDACaches`): `cudaMemPoolTrimTo(pool, 0)` on each active
  GPU's pool; returns the bytes released. Live allocations are untouched.
- `leak_report()` (-> `DumpLeaks`): current device bytes (all active GPUs), host-pool bytes in
  use, and the handles the embedder still holds (fragments, device batches / device arrays,
  allocator-backed Arrow export bytes), plus a text rendering. `clean()` is true when no device
  memory is allocated and no handle is live. It is a leak check only when the embedder holds
  nothing; it is exact only when no query is running.
  Host bytes are informational and not part of `clean()`: an idle engine keeps standing host
  structures in the pools (measured with `configs/small.yaml`: 318.8 MB of the 1 GB host
  capacity right after bring-up, 321.9 MB after the first query - cuDF's small-buffer slabs
  grow on demand and are retained - and unchanged by `clear_caches()`).
  `host_baseline_bytes` is the value at bring-up, for comparison. Device memory, by contrast,
  was 0 bytes on an idle engine before and after queries in the tests.
- `cancel()`: interrupts the execution in progress (the engine polls the connection's interrupt
  flag while it waits for pipelines); the blocked call throws, classified `kCancelled`.
  Cooperative, not immediate. The flag is cleared when the next
  `build`/`run`/`execute_substrait*` begins: a cancel while nothing runs is lost, and a cancel
  between two calls can abort the later one. Tested by cancelling from inside an execution
  (deterministic); cancelling a long-running query from another thread uses the same flag but
  is not covered by a test.

## Threading summary

| Object | Rule |
|--------|------|
| `Context` | One per process (unchanged). `device_memory_stats`, `host_memory_stats`, `host_allocator_stats`, `device_resource_addr`, `leak_report`, `cancel`, `clear_caches`, `trim_device_pools` are thread-safe. `clear_caches` blocks while an execution runs. |
| `Fragment` | Unchanged: `build`, `run` and `execute_substrait*` on one Context run one at a time. The new `push_device`, `push_arrow_device`, `pull_device` follow `push_arrow`'s rules (after build, before run / after run for pull); do not call them concurrently on one Fragment. |
| `PreparedFragment` | Calls are internally serialized. Runs are independent Fragments. |
| `DeviceBatch` | Not thread-safe; distinct handles are independent. |
| `HostAllocator` callbacks | Must be thread-safe and non-throwing. |

## Lifetime summary

Destroy in this order: Arrow device arrays and `DeviceBatch` handles, runs/Fragments,
`PreparedFragment`s, device buffers allocated from `device_resource()`, then the `Context`.
Host Arrow result streams/arrays may outlive the Context (as before); the `HostAllocator` must
outlive them.

## Tests and what is not verified

`test/cpp/exec/test_sirius_ffi_queryaccel.cpp` (tag `[ffi_queryaccel]`, 12 test cases) covers
every item above on one GPU. `test/cpp/exec/test_sirius_ffi_embedder.cpp` gained
`FFI prepared fragments match direct execution on a TPC-H corpus`
(needs `SIRIUS_TPCH_SUBSTRAIT_DIR` and `SIRIUS_TPCH_DATA_DIR`; skipped otherwise): every
corpus query is run directly, twice through one prepared fragment, and once on a Context with
a host allocator, and all four results must be identical.

Run them with a byte-capped engine config, one GPU process at a time:

```
SIRIUS_TEST_INTEGRATION_CONFIG=<small config> build/release/test/cpp/sirius_unittest "[ffi_queryaccel]~[tpch]"
```

Present in the code but not exercised by a test:

- `pull_device` converting a batch the engine spilled to host back to the GPU;
- `push_arrow_device`'s copy path (a decimal of another width/scale than declared); the
  in-place path is tested;
- the unpinned-pool fallback when `cudaHostRegister` fails, and `pin_host_pools = false`;
- the Arrow result copier for nested (struct/list/map), boolean, binary and fixed-size-binary
  columns, and its keep-DuckDB's-buffers fallback (integers, decimals, dates, doubles, strings
  and validity bitmaps are tested, including all 22 TPC-H results);
- host-allocator exhaustion in the middle of a query (only bring-up and result export are
  tested);
- `cancel()` from another thread against a long-running query (cancellation from inside an
  execution is tested);
- `kUnsupportedPlan` and `kDeviceError` from a real engine failure (the mapping is tested with
  synthetic exceptions for `kDeviceError`; no test produces an unsupported plan);
- anything on more than one GPU; batch order of a device-side result under ORDER BY;
- a scan of a zero-row parquet file fails in Sirius today (`Projected column ... not found`),
  with or without these additions, so "no rows" was tested with an empty selection and a
  zero-row input stream instead.

