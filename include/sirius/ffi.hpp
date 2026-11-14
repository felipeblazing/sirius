/*
 * Copyright 2025, Sirius Contributors.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

/*
 * Public C++ surface for embedding Sirius (`Context` and `Fragment`).
 * The embedder is the process that links it: Rust `sirius-ffi` or C++ tests.
 *
 * Intentionally lightweight — a small RAII wrapper that
 * forward-declares the heavy internal type — so consumers bind it without
 * pulling in sirius_context.hpp (and its cudf/rmm/duckdb includes).
 *
 * Symbols are exported with default visibility for both libsirius and the
 * loadable extension. This header is the public C++ API installed by libsirius.
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#ifndef SIRIUS_FFI_EXPORT
#define SIRIUS_FFI_EXPORT __attribute__((visibility("default")))
#endif

namespace sirius::ffi {

class Fragment;
class PreparedFragment;
class DeviceBatch;

/// Stable category of a failure raised by any `sirius::ffi` call. Obtained with
/// `classify_current_exception()` inside a catch block; the exception types themselves are
/// unchanged (see each method's @throws) and their messages are diagnostics, not an interface.
enum class ErrorCategory : std::uint8_t {
  /// Anything not covered below, including engine invariants and unknown exception types.
  kInternal = 0,
  /// A bad argument, a call in the wrong state, or a plan/input that does not validate.
  kInvalidArgument = 1,
  /// The plan is valid but uses something this engine does not run on the GPU.
  kUnsupportedPlan = 2,
  /// A device (GPU) memory allocation or reservation failed.
  kDeviceOutOfMemory = 3,
  /// A host allocation failed: the embedder's host allocator returned null, `std::bad_alloc`,
  /// or DuckDB reported an out-of-memory condition.
  kHostOutOfMemory = 4,
  /// A CUDA or device runtime call failed for a reason other than memory.
  kDeviceError = 5,
  /// The execution was interrupted by `Context::cancel()`.
  kCancelled = 6,
};

/// Category of the exception currently being handled. Call only from inside a catch block
/// (anywhere else it returns kInternal). Never throws. Classification uses the exception's type
/// where the engine preserved it and falls back to DuckDB's error type and, last, to fixed
/// message tokens for failures that crossed a task boundary as text.
SIRIUS_FFI_EXPORT ErrorCategory classify_current_exception() noexcept;

/// Stable lowercase name of a category ("internal", "invalid_argument", "unsupported_plan",
/// "device_out_of_memory", "host_out_of_memory", "device_error", "cancelled").
SIRIUS_FFI_EXPORT const char* error_category_name(ErrorCategory category) noexcept;

/// Embedder-supplied host allocator (the shape of QueryAccel's `HostMemAllocator`). Both
/// callbacks must be thread-safe and must not throw. `allocate` returns memory aligned to
/// `alignment` (a power of two) or nullptr when out of memory; `deallocate` receives the pointer
/// and the same alignment it was allocated with. An allocator is "set" when `allocate` is
/// non-null (then `deallocate` must be non-null too). `ctx` and the callbacks must stay valid
/// until the Context is destroyed AND every Arrow array/stream exported from it is released.
struct HostAllocator {
  void* ctx{nullptr};
  void* (*allocate)(void* ctx, std::size_t bytes, std::size_t alignment) noexcept {nullptr};
  void (*deallocate)(void* ctx, void* pointer, std::size_t alignment) noexcept {nullptr};

  [[nodiscard]] bool is_set() const noexcept { return allocate != nullptr; }
};

/// Everything `make_context_with_options()` accepts. Aggregate; members are appended only.
struct ContextOptions {
  /// YAML config file; empty = built-in defaults.
  std::string config_path;
  /// CUDA-visible device ordinals to bring up; empty = whatever the config selects.
  std::vector<int> gpu_ids;
  /// Host allocator for the engine's host-side memory; unset = Sirius's own allocators.
  /// See `docs/ffi_queryaccel_additions.md` for exactly which allocations it covers.
  HostAllocator host_allocator;
  /// With a host allocator: register (page-lock) each host pool with CUDA, as Sirius's own
  /// pinned pools are. When registration fails the pool is used unpinned and
  /// `HostAllocatorStats::unpinned_pools` counts it.
  bool pin_host_pools{true};
};

/// Byte counters of one memory space (a GPU, or the host tier summed over NUMA spaces).
struct MemoryStats {
  /// Bytes currently allocated from the space's resource.
  std::uint64_t current_bytes{0};
  /// High-water mark of current_bytes since the Context was created.
  std::uint64_t peak_bytes{0};
  /// Configured capacity of the space (`usage_limit` / `capacity` in the config).
  std::uint64_t limit_bytes{0};
  /// Bytes currently promised to reservations (admission), allocated or not.
  std::uint64_t reserved_bytes{0};
};

/// Counters of the embedder's HostAllocator as seen by this Context (all zero when unset).
struct HostAllocatorStats {
  /// Successful allocate() calls not yet matched by deallocate().
  std::uint64_t outstanding_allocations{0};
  /// Bytes of those allocations (as requested, before any rounding the allocator does).
  std::uint64_t outstanding_bytes{0};
  /// High-water mark of outstanding_bytes.
  std::uint64_t peak_bytes{0};
  /// Total successful allocate() calls.
  std::uint64_t total_allocations{0};
  /// allocate() calls that returned nullptr.
  std::uint64_t failed_allocations{0};
  /// Host pools that could not be registered with CUDA and are used unpinned.
  std::uint64_t unpinned_pools{0};
};

/// What `Context::leak_report()` found. "Outstanding" is only a leak when the embedder holds
/// nothing: no Fragment, no DeviceBatch, no unreleased Arrow export, and caches cleared.
struct LeakReport {
  /// Device bytes currently allocated, summed over the active GPUs. Zero on an idle engine.
  std::uint64_t device_bytes{0};
  /// Bytes currently allocated from the host pools (blocks handed out, not pool capacity).
  /// Informational: an idle engine keeps standing host structures (read cache, prefetch
  /// buffers, cuDF's small-buffer slabs, which grow on demand and are retained), so this is
  /// never zero; compare it with host_baseline_bytes.
  std::uint64_t host_bytes{0};
  /// host_bytes as it was when the Context finished bring-up.
  std::uint64_t host_baseline_bytes{0};
  /// Fragments (run states) created on this Context and not yet destroyed.
  std::uint64_t live_fragments{0};
  /// DeviceBatch handles (and Arrow device arrays exported from them) not yet released.
  std::uint64_t live_device_batches{0};
  /// Host Arrow buffers exported through the HostAllocator and not yet released, in bytes.
  std::uint64_t live_export_bytes{0};
  /// One line per space plus the counters above, for logs.
  std::string text;

  /// True when no device memory is allocated and the embedder holds no handle. Host-pool
  /// bytes are not part of the verdict (see host_bytes).
  [[nodiscard]] bool clean() const noexcept
  {
    return device_bytes == 0 && live_fragments == 0 && live_device_batches == 0 &&
           live_export_bytes == 0;
  }
};

/// Wire transport of an object-store snapshot. `kRdma` requires a build that registers an
/// S3-over-RDMA backend and is refused otherwise.
enum class Transport : std::uint8_t { kAuto, kHttp, kRdma };
/// Where SigV4 authentication travels: in the URL query (works everywhere AWS does) or in the
/// `Authorization` header (for gateways that prefer header auth).
enum class SigningMode : std::uint8_t { kPresigned, kHeader };

/// Immutable object-store (S3 API) settings of a `Context`: the origin, region, static
/// credentials, transport, signing form and trust anchor used by every remote read of an
/// execution that captured this snapshot. Aggregate — construct with designated initializers,
/// share by pointer, derive a snapshot with new credentials through `with_credentials()`.
///
/// Supported: path-style `s3://` URIs only (`s3a://` and other schemes are refused); static
/// credentials (IAM roles and instance profiles are resolved by the caller); TLS peer
/// verification is always on; no proxy, no client certificates, no virtual-hosted addressing,
/// no automatic refresh. Members are appended only once the type ships; before the first
/// release the `transport` / `signing_mode` enums replaced string fields (rebuild embedders).
struct SIRIUS_FFI_EXPORT ObjectStoreConfig {
  /// Required. `"https://host[:port]"` or `"http://host[:port]"`; no path, query or fragment.
  const std::string endpoint;
  /// Required. SigV4 signing region.
  const std::string region;
  /// Required.
  const std::string access_key;
  /// Required. Never logged and never echoed in error texts.
  const std::string secret_key;
  /// STS temporary-credential session token; empty for long-lived keys.
  const std::string session_token;
  /// Wire transport; `Transport::kRdma` is refused unless the build registers that backend.
  const Transport transport{Transport::kAuto};
  /// SigV4 placement; see `SigningMode`.
  const SigningMode signing_mode{SigningMode::kPresigned};
  /// PEM CA bundle used to verify the endpoint's TLS certificate; empty uses the system trust
  /// store.
  const std::string ca_bundle_path;
  /// Namespace this snapshot may read: empty = the default scope, serving any `s3://` object at
  /// the endpoint that no published prefix claims; `"s3://bucket/"` or `"s3://bucket/prefix/"`
  /// limits reads to that prefix. Whenever at least one snapshot is published, a key that cannot
  /// be matched byte-for-byte — an empty object key, an empty, `.` or `..` segment, or a raw `%`
  /// byte — is refused before binding (`object_store_scope`) regardless of which scope would
  /// serve it: the store or transport may normalize such a key into a published prefix's
  /// namespace, so even the default scope does not serve it. The gate classifies the raw key
  /// suffix when a scheme and bucket/key separator are present; scope resolution is not full URI
  /// validation. URI key spellings containing `%` are unsupported by this resolver. Key bytes are
  /// never rewritten, and only the scheme is case-folded for matching.
  const std::string uri_prefix;

  /// A new snapshot with these credentials and every other field copied from `*this`, which is
  /// left unchanged. No validation, no I/O. Use an empty token for long-lived keys.
  [[nodiscard]] std::shared_ptr<ObjectStoreConfig> with_credentials(
    const std::string& new_access_key,
    const std::string& new_secret_key,
    const std::string& new_session_token) const;
};

/// RAII handle to a Sirius engine context.
///
/// Constructing a `Context` brings up an initialized engine (a
/// `duckdb::SiriusContext`) and an embedded in-process DuckDB whose connection
/// has that engine registered as the `sirius_state` so the GPU executor can find
/// it. DuckDB is used only to lower a Substrait plan to a DuckDB
/// `LogicalOperator` (the translation step) and to own the catalog. Execution
/// runs directly on the Sirius engine, not through DuckDB's query pipeline.
///
/// Held from Rust via `cxx::UniquePtr`; created by `make_context()` /
/// `make_context_from_config()` and freed when the `UniquePtr` drops. The
/// constructors can throw (bad config, GPU bring-up failure); the `make_*`
/// factories are bound as fallible so failures surface as errors.
///
/// At most one `Context` may be alive in a process at a time. The engine
/// installs process-wide state (cuDF's pinned memory resource, telemetry
/// registries), so every constructor throws `std::logic_error` while another
/// `Context` exists. A new `Context` may be created once the previous one is
/// destroyed, including on a different GPU set.
class SIRIUS_FFI_EXPORT Context {
 public:
  Context();
  explicit Context(const std::string& config_path);
  /// Engine on exactly `gpu_ids` (CUDA-visible ordinals). Config is loaded from
  /// `config_path` (built-in defaults when empty); then topology `gpu_ids` is overridden,
  /// any `num_gpus` key is dropped, and `gpus_per_query` is set so one query may use every
  /// listed GPU.
  /// @throws std::invalid_argument on an empty list, a negative or duplicate id, or an id
  ///         >= the visible device count; std::logic_error if another Context is alive;
  ///         std::runtime_error on config / GPU bring-up failure.
  Context(const std::string& config_path, const std::vector<int>& gpu_ids);
  ~Context();

  Context(const Context&)            = delete;
  Context& operator=(const Context&) = delete;

  /// Executes a serialized Substrait plan on the GPU, writing the results to the
  /// Arrow C Data Interface stream at `out_stream_addr` (one schema, a sequence
  /// of record batches). `out_stream_addr` is the address of a caller-owned
  /// `ArrowArrayStream` that the caller releases per the Arrow ABI. Throws on
  /// translation or execution failure. The stream keeps the database context alive until
  /// released; its last release can tear down the engine on the releasing thread.
  void execute_substrait(const std::string& plan, std::uintptr_t out_stream_addr);

  /// The published snapshot that would serve `uri`: after the key gate below, the one with the
  /// longest `uri_prefix` the URI starts with (scheme compared case-insensitively, the rest
  /// byte-exact; the default scope matches any remaining URI — which schemes a route supports is
  /// decided by the route), or nullptr when nothing is published or no scope matches.
  /// Administrative observation only: executions resolve against the set they captured when
  /// their binding began. Thread-safe.
  /// @throws std::runtime_error (`object_store_scope:`) when at least one snapshot is published
  /// and the key cannot be matched byte-for-byte (an empty key, an empty, `.` or `..` segment, or
  /// a raw `%` byte) — checked before any scope is selected, default scope included.
  [[nodiscard]] std::shared_ptr<ObjectStoreConfig> object_store_config_for(
    std::string_view uri) const;

  /// Publish `cfg` for the scope named by its `uri_prefix` (exact bytes; empty = the default
  /// scope), atomically replacing a snapshot already published for that key and leaving other
  /// keys unchanged. Checks `cfg` (required fields non-empty, endpoint shape, `ca_bundle_path` a
  /// readable regular file, `uri_prefix` shape) and that the configured IO backend honors every
  /// option — an option the backend would ignore is refused, nothing is silently dropped. No
  /// network access and no IO resources are created here. `execute_substrait()` and
  /// `Fragment::build()` capture the set current when their binding begins and keep it for that
  /// execution; a replacement affects later executions only. Thread-safe; may be called while
  /// queries run (logically const: the context identity is unchanged).
  /// @throws std::invalid_argument for a null `cfg` or an offending field (never a value).
  void put_object_store(std::shared_ptr<ObjectStoreConfig> cfg) const;

  /// Remove the snapshot published for `uri_prefix` (exact bytes; empty = the default scope);
  /// no-op when none is published for it. Thread-safe.
  /// @throws std::invalid_argument for a malformed prefix (never a value); the set is unchanged.
  void drop_object_store(std::string_view uri_prefix) const;

  /// Same contract as execute_substrait, but `json_plan` is a Substrait `Plan` in protobuf JSON
  /// (as accepted by JsonStringToMessage; camelCase or snake_case field names).
  /// @throws std::invalid_argument when the JSON does not parse as a Substrait Plan (message
  ///         includes the parse error); otherwise as execute_substrait.
  void execute_substrait_json(const std::string& json_plan, std::uintptr_t out_stream_addr);

  /// GPUs this engine actually brought up, sorted ascending (Sirius sorts and dedups
  /// active ids in SiriusContext::initialize). Thread-safe (const).
  [[nodiscard]] std::unique_ptr<std::vector<int>> active_gpu_ids() const;

  // --- Memory (QueryAccel additions) -----------------------------------------------------------

  /// Device memory counters of active GPU `gpu_id`. Thread-safe.
  /// @throws std::invalid_argument when `gpu_id` is not an active GPU.
  [[nodiscard]] MemoryStats device_memory_stats(int gpu_id) const;

  /// Host-pool counters, summed over the host memory spaces. Thread-safe.
  [[nodiscard]] MemoryStats host_memory_stats() const;

  /// Counters of the HostAllocator this Context was created with. Thread-safe.
  [[nodiscard]] HostAllocatorStats host_allocator_stats() const;

  /// Address of the `rmm::device_async_resource_ref` of active GPU `gpu_id`: Sirius's
  /// reservation-aware device resource, the same one its operators allocate from. Cast with
  /// `sirius::ffi::device_resource()` from <sirius/ffi_device.hpp> (which needs rmm headers), or
  /// `*reinterpret_cast<rmm::device_async_resource_ref*>(addr)`. The pointee lives as long as
  /// the Context; allocations made through it count in device_memory_stats() and must be freed
  /// before the Context is destroyed. Allocate with that GPU as the current CUDA device.
  /// Thread-safe.
  /// @throws std::invalid_argument when `gpu_id` is not an active GPU.
  [[nodiscard]] std::uintptr_t device_resource_addr(int gpu_id) const;

  // --- Cache and memory control ----------------------------------------------------------------

  /// Drop the engine's cached data: the scan read cache (cached parquet chunks, with their
  /// file entries and any pinned ranges) on every I/O context. Waits for the execution slot, so
  /// it never runs under a query; a query started afterwards re-reads its inputs. Does not
  /// shrink the host pools (they are fixed-size and never returned) nor DuckDB's parquet footer
  /// cache. Thread-safe.
  void clear_caches();

  /// Return unused device memory held by each active GPU's CUDA memory pool to the driver
  /// (cudaMemPoolTrimTo(pool, 0)). Live allocations are untouched. Thread-safe.
  /// @return bytes released, summed over GPUs (pool-reserved before minus after).
  std::uint64_t trim_device_pools();

  /// Snapshot of what is still allocated or held; see LeakReport. Thread-safe; exact only
  /// when no query is running.
  [[nodiscard]] LeakReport leak_report() const;

  /// Interrupt the execution in progress on this Context (Fragment::run or execute_substrait*),
  /// which then throws; `classify_current_exception()` reports kCancelled. The engine polls the
  /// flag while it waits for pipelines, so cancellation is cooperative, not immediate. The flag
  /// is cleared when the next build()/run()/execute begins, so a cancel() that arrives while
  /// nothing runs is lost, and one that arrives between two calls can abort the later one.
  /// Thread-safe; the only Context member meant to be called while another call is blocked.
  void cancel() noexcept;

 private:
  struct Impl;
  explicit Context(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;

  friend class Fragment;
  friend class PreparedFragment;
  friend class DeviceBatch;
  friend SIRIUS_FFI_EXPORT std::unique_ptr<Fragment> make_fragment(Context& context);
  friend SIRIUS_FFI_EXPORT std::unique_ptr<PreparedFragment> make_prepared_fragment(
    Context& context);
  friend SIRIUS_FFI_EXPORT std::unique_ptr<DeviceBatch> make_device_batch_from_table_addr(
    Context& context, std::uintptr_t cudf_table_addr, int gpu_id);
  friend SIRIUS_FFI_EXPORT std::unique_ptr<Context> make_context_from_config(
    const std::string& config_path, std::shared_ptr<ObjectStoreConfig> cfg);
  friend SIRIUS_FFI_EXPORT std::unique_ptr<Context> make_context_with_options(
    const ContextOptions& options);
};

/// One GPU-resident table: a batch of a device-side result, or a table the embedder built. The
/// data stays on the GPU; this handle shares ownership of it with the engine.
///
/// Lifetime: must be destroyed before its Context. An Arrow device array exported from it keeps
/// the data alive on its own (the handle may be destroyed first), but must also be released
/// before the Context is destroyed. Not thread-safe; distinct handles are independent. The
/// handle is the only owner of a pulled batch, so the engine never spills or moves it.
class SIRIUS_FFI_EXPORT DeviceBatch {
 public:
  ~DeviceBatch();
  DeviceBatch(const DeviceBatch&)            = delete;
  DeviceBatch& operator=(const DeviceBatch&) = delete;

  /// True once Fragment::push_device() consumed the batch; every accessor below then throws
  /// std::logic_error.
  [[nodiscard]] bool empty() const noexcept;

  [[nodiscard]] std::uint64_t num_rows() const;
  [[nodiscard]] std::uint32_t num_columns() const;
  /// CUDA-visible ordinal of the GPU holding the data.
  [[nodiscard]] int gpu_id() const;
  /// Device bytes the batch occupies, as the engine accounts it.
  [[nodiscard]] std::uint64_t size_bytes() const;

  /// Address of a `cudf::table_view` over the data (borrowed; valid while this handle lives).
  /// Use `sirius::ffi::table_view()` from <sirius/ffi_device.hpp>. Columns are in output order
  /// with the cuDF carrier types of the fragment's output_types() / result_types().
  [[nodiscard]] std::uintptr_t table_view_addr() const;

  /// Export as Arrow C Device Data: writes an `ArrowDeviceArray` (device_type ARROW_DEVICE_CUDA,
  /// a struct array with one child per column) at `out_device_array_addr` and, when
  /// `out_schema_addr` is non-zero, its `ArrowSchema` there (column names `names[i]`, or
  /// `col_<i>` when `names` is empty). Both are caller-owned and released per the Arrow ABI.
  /// Zero-copy for fixed-width, string and nested columns; cuDF copies on the device where its
  /// layout differs from Arrow's (BOOLEAN to a bitmap, and decimals narrower than 128 bits are
  /// exported as cuDF's interop does). The array shares ownership of the batch.
  /// Callable any number of times.
  /// @throws std::invalid_argument on a null array address or a `names` count that is neither
  ///         zero nor num_columns(); cuDF's interop errors otherwise.
  void export_arrow_device(std::uintptr_t out_device_array_addr,
                           std::uintptr_t out_schema_addr,
                           const std::vector<std::string>& names = {}) const;

 private:
  struct Impl;
  explicit DeviceBatch(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;

  friend class Fragment;
  friend SIRIUS_FFI_EXPORT std::unique_ptr<DeviceBatch> make_device_batch_from_table_addr(
    Context& context, std::uintptr_t cudf_table_addr, int gpu_id);
};

/// One plan fragment of a multi-fragment query, executed on this process's [`Context`].
///
/// A fragment is either **intermediate** (declares output streams, rooted in a streaming sink)
/// or a **result** fragment (no output streams, produces Arrow). Both kinds may declare input
/// streams fed by other fragments without copying.
///
/// Usage order: declare inputs/outputs → build → relay_from every sender → run →
/// drain via relay_from or result_to_arrow.
///
/// Any number of fragments may be built before any runs; run them in any order where each
/// source runs before its receiver's relay_from. build(), run() and Context::execute_substrait
/// execute one at a time per Context: a concurrent call waits for the one in progress. run() and
/// destruction may happen on a thread other than build()'s.
class SIRIUS_FFI_EXPORT Fragment {
 public:
  ~Fragment();

  Fragment(const Fragment&)            = delete;
  Fragment& operator=(const Fragment&) = delete;

  /// Declare one column of input stream `stream_id` (in plan order). `type` is a DuckDB type
  /// name (`BIGINT`, `DECIMAL(15,2)`, `DATE`, …).
  /// @throws after build().
  void declare_input_column(std::uint64_t stream_id,
                            const std::string& name,
                            const std::string& type);

  /// Declare a sender that must close input stream `stream_id` before it ends. With none
  /// declared the stream expects single sender 0.
  /// @throws after build().
  void declare_input_sender(std::uint64_t stream_id, std::uint32_t sender_id);

  /// Declare the row count of input stream `stream_id`, summed over its senders, so the
  /// optimizer can pick a join's build side. Undeclared streams plan as 1 row. Last call wins.
  /// @throws after build().
  void declare_input_cardinality(std::uint64_t stream_id, std::uint64_t rows);

  /// Declare an output stream. A fragment with no output stream is a result fragment; two or
  /// more need declare_output_broadcast() or declare_output_hash_key(), or build() throws.
  /// @throws after build() or on duplicate id.
  void declare_output(std::uint64_t stream_id);

  /// Every output receives the full fragment output (broadcast sink). Requires at least two
  /// declared outputs: build() rejects a partition mode declared on 0 or 1 outputs rather than
  /// silently ignoring it. Mutually exclusive with declare_output_hash_key.
  /// @throws after build() or after declare_output_hash_key(), or from build() itself when
  /// fewer than two outputs are declared.
  void declare_output_broadcast();

  /// Declare one hash-partition key column for a multi-output sink. Call once per key in
  /// partition-expression order. Requires at least two declared outputs, same as
  /// declare_output_broadcast(). Mutually exclusive with declare_output_broadcast.
  /// @throws after build() or after declare_output_broadcast(), or from build() itself when
  /// fewer than two outputs are declared or the key column is out of range or of an
  /// unsupported type (integer, boolean, varchar, and decimal keys are supported).
  void declare_output_hash_key(std::uint32_t column_index);

  /// Restrict every parquet scan of local file `path` in this fragment's plan to the row
  /// groups `row_groups` (0-based ordinals in the file's footer order; sorted and deduplicated
  /// here; an empty list reads no rows). `path` is a plain path or a `file:` URI and must name
  /// the file the plan's LocalFiles item names. The selection applies to every read of that
  /// file in the plan; statistics pruning still applies within it. The columns read are the
  /// ones the plan's ReadRel projects. Last call per path wins.
  /// @throws after build(); std::invalid_argument on an empty path or a negative ordinal.
  /// build() throws when no parquet scan of the plan reads `path` or the path is remote; run()
  /// throws when an ordinal is past the file's row-group count.
  void declare_parquet_row_groups(const std::string& path,
                                  const std::vector<std::int32_t>& row_groups);

  /// Lower and plan `substrait_plan` against the declared streams.
  /// Creates a view `sirius_stream_<id>` for each declared input stream. A failed build() rolls
  /// back and leaves the Fragment unbuilt, so it may be called again.
  /// @throws if already built, on an unknown input type name, a declared input the plan never
  /// reads, an invalid output partitioning (see declare_output*), or translation/planning
  /// failure.
  void build(const std::string& substrait_plan);

  /// JSON twin of build(); identical declare/rollback/throw contract; parse errors throw
  /// std::invalid_argument and leave the Fragment unbuilt.
  void build_json(const std::string& json_plan);

  /// Feed host Arrow data into declared input stream `stream_id`, then close `sender_id`.
  /// Takes ownership of the ArrowArrayStream at `arrow_array_stream_addr` (the caller's struct
  /// has release == nullptr on return, success or failure) and releases it before returning.
  /// Columns match the stream's declared columns by position and count (names not compared).
  /// Each column is converted to its declared DuckDB type:
  ///   decimal128(p,s) (any p<=38) -> DECIMAL(P,S), 5 <= P <= 38 (DuckDB stores P <= 4 as INT16,
  ///     which has no cuDF type). A larger Arrow scale rounds half away from zero, as a DuckDB
  ///     CAST does (1.2350 -> 1.24 for DECIMAL(15,2)); a smaller one rescales exactly. A value
  ///     that does not fit DECIMAL(P,S) (after rounding) throws.
  ///   date32 -> DATE; int32 -> INTEGER; int64 -> BIGINT; double -> DOUBLE;
  ///   utf8 / large_utf8 / string_view -> VARCHAR
  /// Device memory comes from Sirius's memory reservation manager; currently every batch goes on
  /// the first active GPU. Pushed batches stay there until run(), outside any query's memory
  /// accounting and not spillable, so the pushed input must fit in that GPU's memory budget.
  /// Zero-row streams are valid.
  /// Must be called after build()/build_json() and before run().
  /// A failure after at least one batch was pushed leaves a partial input with `sender_id` still
  /// open: every later push_arrow, relay_from, close_input and run() on this Fragment then throws
  /// std::logic_error naming that failure, and the Fragment must be discarded. A failure before
  /// the first batch pushes nothing and leaves the sender open.
  /// @return number of batches pushed.
  /// @throws std::logic_error before build, after run, or after an earlier push_arrow failed
  ///         mid-stream; std::invalid_argument on an undeclared stream, a sender outside the
  ///         declared set, a column-count mismatch, an unconvertible type (message names stream
  ///         id, column index, Arrow type, declared type), or a decimal value that overflows its
  ///         declared precision; std::runtime_error when get_next fails, the input already ended,
  ///         or the engine has no active GPU.
  std::size_t push_arrow(std::uint64_t stream_id,
                         std::uintptr_t arrow_array_stream_addr,
                         std::uint32_t sender_id);

  /// Give one GPU-resident batch to declared input stream `stream_id` without a host round trip
  /// and without copying. The batch is consumed: on success `batch.empty()` is true and only its
  /// destructor may be called (the engine owns the data and may spill or consume it); on
  /// failure the handle is unchanged. Does NOT close a sender: call close_input() when the
  /// stream is complete. The batch's columns must have exactly the cuDF carrier types of the
  /// stream's declared columns (as a DeviceBatch pulled from an output whose output_types()
  /// were declared does), on the GPU the fragment ingests on (the lowest active GPU).
  /// @throws std::logic_error before build, after run, after a push_arrow failed mid-stream, on
  ///         an already consumed batch, or while an Arrow device array exported from the batch
  ///         is still unreleased; std::invalid_argument on an undeclared stream, a batch of
  ///         another Context, a column-count or type mismatch, or a batch on another GPU;
  ///         std::runtime_error when the input already ended.
  void push_device(std::uint64_t stream_id, DeviceBatch& batch);

  /// Feed one Arrow C Device Data array into declared input stream `stream_id`. Takes ownership
  /// of the `ArrowDeviceArray` at `device_array_addr` (the caller's struct has release ==
  /// nullptr on return, success or failure); the `ArrowSchema` at `schema_addr` is borrowed.
  /// The array must be a struct array on ARROW_DEVICE_CUDA whose device_id is the fragment's
  /// ingest GPU. When every column already has the declared cuDF carrier type the device
  /// buffers are used in place (zero-copy; the array is released when the engine drops the
  /// batch); otherwise decimals of another width or scale are cast and the batch is copied on
  /// the device. Either way nothing goes through host memory. Does NOT close a sender.
  /// @throws as push_device; std::invalid_argument also for a null address, a released array,
  ///         a non-CUDA device type, or a column cuDF cannot import or convert.
  void push_arrow_device(std::uint64_t stream_id,
                         std::uintptr_t device_array_addr,
                         std::uintptr_t schema_addr);

  /// Take the next batch parked on output stream `stream_id` of an intermediate fragment, as a
  /// GPU-resident handle; nullptr when the stream is drained. Batches come in the order the
  /// sink parked them. A batch the engine spilled to host while parked is brought back to the
  /// GPU first. A fragment with one declared output and no partitioning is the device-side twin
  /// of a result fragment: declare_output(id), build, run, then drain with this.
  /// @throws before a successful run(), on an unknown id or a result fragment, or with the
  ///         run's failure after a failed run().
  [[nodiscard]] std::unique_ptr<DeviceBatch> pull_device(std::uint64_t stream_id);

  /// Column names of a result fragment's output, in order.
  /// @throws before build() or on an intermediate fragment.
  [[nodiscard]] std::unique_ptr<std::vector<std::string>> result_names() const;

  /// DuckDB type-name strings of a result fragment's output columns.
  /// @throws before build() or on an intermediate fragment.
  [[nodiscard]] std::unique_ptr<std::vector<std::string>> result_types() const;

  /// Move every batch on `source`'s output stream `source_stream_id` into this fragment's
  /// input stream `input_stream_id`, then close `sender_id` on it. Must be called after
  /// source.run() and before this->run(). Every check below runs before any data moves, except
  /// an input that already ended: that throws on the first batch, which is lost.
  /// When this closes the last open sender of an input that never received a batch, one zero-row
  /// batch of the declared types is pushed first, so an ungrouped aggregate still emits its row.
  /// @return number of batches moved.
  /// @throws before either fragment's build(), when the source has not run or its run() failed,
  /// after this->run(), when the source is a result fragment or on another Context, on an
  /// undeclared input or unknown stream id, on a sender outside the declared set, on a schema
  /// mismatch, when the input already ended, or (std::logic_error) after a push_arrow into this
  /// fragment failed mid-stream.
  std::size_t relay_from(Fragment& source,
                         std::uint64_t source_stream_id,
                         std::uint64_t input_stream_id,
                         std::uint32_t sender_id);

  /// Close sender `sender_id` on input stream `stream_id`. EOS mirror for remote senders
  /// (relay_from closes its own sender). Idempotent per sender. Closing the last open sender of
  /// an input that never received a batch pushes one zero-row batch of the declared types, so an
  /// ungrouped aggregate over the empty input still emits its row.
  /// @throws before build(), on unknown stream/sender, or (std::logic_error) after a push_arrow
  /// into this fragment failed mid-stream.
  void close_input(std::uint64_t stream_id, std::uint32_t sender_id);

  /// Execute the fragment and block until pipelines finish. Every input must be closed first
  /// (relay_from and close_input close their sender). Runs once; after a failure, build a new
  /// fragment.
  /// @throws before build(), while an input is open (the fragment stays runnable), on a second
  /// call, on execution failure, or (std::logic_error) after a push_arrow failed mid-stream.
  void run();

  /// Write this result fragment's rows into the caller-owned ArrowArrayStream at
  /// `out_stream_addr` (Arrow C Data Interface). Same contract as Context::execute_substrait.
  /// Callable once.
  /// @throws on an intermediate fragment, before a successful run(), or when already called.
  void result_to_arrow(std::uintptr_t out_stream_addr);

  /// Batches currently parked on output stream `stream_id`. For diagnostics. 0 before build().
  /// @throws after build() on an unknown id, including any id on a result fragment.
  [[nodiscard]] std::size_t output_batch_count(std::uint64_t stream_id) const;

  /// Total rows parked on output stream `stream_id`, without draining it. A throw means the
  /// count is unknown: callers feeding declare_input_cardinality() leave the stream undeclared.
  /// @throws before build(), on an unknown id, or on a parked batch that is not GPU-resident
  ///         (a spilled batch's row count is not readable without materializing it).
  [[nodiscard]] std::uint64_t output_row_count(std::uint64_t stream_id) const;

  /// DuckDB type-name strings for each output column. Matches what declare_input_column accepts.
  /// @throws before build() or on a result fragment.
  [[nodiscard]] std::unique_ptr<std::vector<std::string>> output_types() const;

 private:
  struct Impl;
  explicit Fragment(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;

  friend class PreparedFragment;
  friend SIRIUS_FFI_EXPORT std::unique_ptr<Fragment> make_fragment(Context& context);
};

/// A fragment declared and planned once, then executed any number of times.
///
/// Declare inputs/outputs exactly as on a Fragment, call prepare()/prepare_json() once, then
/// call new_run() per execution. Each run is an ordinary built Fragment with its own input
/// queues, bindings and result: push_arrow/push_device/relay_from/close_input, run(), then
/// result_to_arrow() or pull_device(). Runs never share input bindings or results, and a run
/// may be abandoned at any point without affecting the PreparedFragment or other runs.
///
/// What is done once (in prepare): JSON parsing, the plan's scan-input inspection, Substrait
/// lowering, binding and optimization against the declared schema, and a full physical-plan
/// generation that validates the plan (so an unsupported plan fails in prepare, not in the
/// first run). What is repeated per new_run(): a copy of the optimized logical plan (or, when
/// `replans()` is true, the lowering itself) and physical plan generation, because a Sirius
/// physical plan owns its per-execution state and cannot be reset.
///
/// Threading: prepare() and new_run() take the Context's connection lock like Fragment::build.
/// One PreparedFragment may be used from several threads as long as calls on it are not
/// concurrent; the runs it produces follow Fragment's rules (executions on one Context are
/// serialized). The Context must outlive the PreparedFragment and every run.
class SIRIUS_FFI_EXPORT PreparedFragment {
 public:
  ~PreparedFragment();
  PreparedFragment(const PreparedFragment&)            = delete;
  PreparedFragment& operator=(const PreparedFragment&) = delete;

  /// Same contracts as the Fragment methods of the same names; all throw after prepare().
  void declare_input_column(std::uint64_t stream_id,
                            const std::string& name,
                            const std::string& type);
  void declare_input_sender(std::uint64_t stream_id, std::uint32_t sender_id);
  void declare_input_cardinality(std::uint64_t stream_id, std::uint64_t rows);
  void declare_output(std::uint64_t stream_id);
  void declare_output_broadcast();
  void declare_output_hash_key(std::uint32_t column_index);
  void declare_parquet_row_groups(const std::string& path,
                                  const std::vector<std::int32_t>& row_groups);

  /// Plan `substrait_plan` (serialized Substrait `Plan` bytes) against the declarations. A
  /// failed prepare leaves the object unprepared and may be retried.
  /// @throws if already prepared; otherwise as Fragment::build.
  void prepare(const std::string& substrait_plan);

  /// JSON twin of prepare(); parse errors throw std::invalid_argument.
  void prepare_json(const std::string& json_plan);

  /// A new, independent run state: a built Fragment ready for inputs and run(). Object-store
  /// snapshots are captured per run, as by Fragment::build.
  /// @throws std::logic_error before prepare(); otherwise as Fragment::build (for example when a
  ///         file the plan reads changed or disappeared since prepare()).
  [[nodiscard]] std::unique_ptr<Fragment> new_run();

  /// True when new_run() repeats Substrait lowering because the optimized logical plan could
  /// not be copied (DuckDB cannot serialize one of its operators); false when each run starts
  /// from a copy of the plan optimized in prepare().
  /// @throws std::logic_error before prepare().
  [[nodiscard]] bool replans() const;

  /// Number of new_run() calls that succeeded.
  [[nodiscard]] std::uint64_t run_count() const noexcept;

  /// Output column names / DuckDB type names. For a result fragment (no declared outputs)
  /// these are the result's; for an intermediate one, names are empty and types are the
  /// sink's (as Fragment::output_types()).
  /// @throws std::logic_error before prepare().
  [[nodiscard]] std::unique_ptr<std::vector<std::string>> output_names() const;
  [[nodiscard]] std::unique_ptr<std::vector<std::string>> output_types() const;

 private:
  struct Impl;
  explicit PreparedFragment(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;

  friend SIRIUS_FFI_EXPORT std::unique_ptr<PreparedFragment> make_prepared_fragment(
    Context& context);
};

/// Create a [`Context`] configured from built-in defaults.
SIRIUS_FFI_EXPORT std::unique_ptr<Context> make_context();

/// Create a [`Context`] configured from the YAML file at `config_path`.
SIRIUS_FFI_EXPORT std::unique_ptr<Context> make_context_from_config(const std::string& config_path);

/// Create a [`Context`] configured from the YAML file at `config_path` (empty = built-in
/// defaults) with `cfg` as its object-store snapshot (nullptr = no object store). `cfg` is
/// checked as by `Context::put_object_store()` before the engine is brought up, so a rejected
/// snapshot leaves no engine state. Throws like the other factories (unreadable config file,
/// engine bring-up failure) and `std::invalid_argument` for a rejected `cfg`.
SIRIUS_FFI_EXPORT std::unique_ptr<Context> make_context_from_config(
  const std::string& config_path, std::shared_ptr<ObjectStoreConfig> cfg);

/// Create a [`Context`] on exactly `gpu_ids`. Factory twin of
/// `Context(config_path, gpu_ids)`, with the same throws.
SIRIUS_FFI_EXPORT std::unique_ptr<Context> make_context_with_gpus(
  const std::vector<int>& gpu_ids, const std::string& config_path = {});

/// Create a [`Context`] from `options`: config file, optional explicit GPU list (as
/// make_context_with_gpus) and optional host allocator. With a host allocator set:
///   - every host memory pool of the engine (the HOST tier: spilled batches, scan read buffers,
///     host staging of results, and the small-buffer slabs cuDF uses for pinned host memory)
///     is allocated through it, in pool-sized chunks, page-aligned;
///   - the embedded DuckDB instance allocates through it (bind/optimizer scratch and the
///     materialized result a result fragment holds until it is exported);
///   - Arrow buffers of result_to_arrow()/execute_substrait*() streams are allocated through it.
/// `allocate` returning nullptr surfaces as an exception classified kHostOutOfMemory.
/// @throws std::invalid_argument when only one of the allocator callbacks is set, or as
///         make_context_with_gpus for a bad GPU list; std::logic_error if another Context is
///         alive; std::runtime_error on config or bring-up failure.
SIRIUS_FFI_EXPORT std::unique_ptr<Context> make_context_with_options(const ContextOptions& options);

/// Create a [`PreparedFragment`] on `context`. The context must outlive it and its runs.
SIRIUS_FFI_EXPORT std::unique_ptr<PreparedFragment> make_prepared_fragment(Context& context);

/// Wrap a `cudf::table` the embedder built on active GPU `gpu_id` as a DeviceBatch (for
/// Fragment::push_device). `cudf_table_addr` is the address of a `cudf::table`, which is moved
/// from (left empty). Its buffers should come from `Context::device_resource_addr(gpu_id)` so
/// they are accounted; any device memory valid on that GPU works. The typed wrapper is
/// `sirius::ffi::make_device_batch()` in <sirius/ffi_device.hpp>.
/// @throws std::invalid_argument on a null address or an inactive GPU.
SIRIUS_FFI_EXPORT std::unique_ptr<DeviceBatch> make_device_batch_from_table_addr(
  Context& context, std::uintptr_t cudf_table_addr, int gpu_id);

/// Create a [`Fragment`] on `context`. The context must outlive it.
SIRIUS_FFI_EXPORT std::unique_ptr<Fragment> make_fragment(Context& context);

/// DuckDB view name a plan must read to consume input stream `stream_id`.
/// Fragment::build() creates this view; the plan emits a read of this name where a file scan
/// would otherwise appear.
SIRIUS_FFI_EXPORT std::unique_ptr<std::string> stream_view_name(std::uint64_t stream_id);

}  // namespace sirius::ffi
