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

// Implementation of sirius/ffi.hpp. This translation unit sees the heavy internal types so
// consumers (e.g. the Rust bindings) never include sirius_context.hpp.

#include "config.hpp"                                    // duckdb::Config::LOG_*
#include "core_functions_extension.hpp"                  // duckdb::CoreFunctionsExtension
#include "cudf/cudf_utils.hpp"                           // sirius::require_cudf_type
#include "data/data_batch_utils.hpp"                     // sirius::make_data_batch
#include "data/sirius_converter_registry.hpp"            // sirius::converter_registry
#include "duckdb/common/arrow/arrow.hpp"                 // ArrowArray, ArrowSchema, ArrowArrayStream
#include "duckdb/common/enums/optimizer_type.hpp"        // duckdb::OptimizerType
#include "duckdb/execution/column_binding_resolver.hpp"  // duckdb::ColumnBindingResolver
#include "duckdb/main/client_context.hpp"                // duckdb::ClientContext
#include "duckdb/main/config.hpp"                        // duckdb::DBConfig
#include "duckdb/main/connection.hpp"                    // duckdb::Connection
#include "duckdb/main/database.hpp"                      // duckdb::DuckDB
#include "duckdb/main/prepared_statement_data.hpp"       // duckdb::PreparedStatementData
#include "duckdb/main/query_result.hpp"                  // duckdb::QueryResult
#include "duckdb/main/relation.hpp"                      // duckdb::Relation
#include "duckdb/main/settings.hpp"
#include "duckdb/optimizer/optimizer.hpp"                  // duckdb::Optimizer
#include "duckdb/parser/statement/relation_statement.hpp"  // duckdb::RelationStatement
#include "duckdb/planner/planner.hpp"                      // duckdb::Planner
#include "exec/arrow_result_stream.hpp"
#include "exec/stream_bind_catalog.hpp"   // sirius::exec::stream_bind_catalog
#include "exec/stream_plan_bindings.hpp"  // sirius::exec::register_stream_source_function
#include "exec/streaming_fragment.hpp"    // sirius::exec::streaming_fragment, fragment_spec
#include "from_substrait.hpp"             // duckdb::SubstraitToDuckDB (compiled into libsirius)
#include "helper/type_conversions.hpp"    // sirius::from_duckdb
#include "io/rest/s3/endpoint.hpp"        // sirius::io::rest::s3::parse_endpoint
#include "io/s3/scope_policy.hpp"
#include "log/logging.hpp"                    // SIRIUS_LOG_INFO
#include "parquet_extension.hpp"              // duckdb::ParquetExtension
#include "planner/substrait_scan_ranges.hpp"  // sirius::planner::scan_byte_ranges_state
#include "planner/unsupported_optimizers.hpp"
#include "scan_manager/config.hpp"  // sirius::scan_manager::scan_manager_config
#include "sirius/ffi.hpp"
#include "sirius_config.hpp"   // sirius::sirius_config
#include "sirius_context.hpp"  // duckdb::SiriusContext
#include "sirius_ffi_testing.hpp"

#include <cucascade/io/io_errors.hpp>  // cucascade::io::credential_error

#include <cudf/interop.hpp>
#include <cudf/reduction.hpp>
#include <cudf/round.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/unary.hpp>

#include <rmm/cuda_device.hpp>
#include <rmm/cuda_stream.hpp>

#include <cuda_runtime_api.h>

#include <google/protobuf/util/json_util.h>  // DuckDB-vendored: duckdb::google::protobuf
#include <substrait/plan.pb.h>
#include <yaml-cpp/yaml.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <stdexcept>
#include <string_view>
#include <utility>

// ArrowDeviceArray, from the Arrow C device data interface
// (https://arrow.apache.org/docs/format/CDeviceDataInterface.html). The interface is ABI-stable
// and its spec asks consumers to copy these definitions rather than depend on libarrow, which
// Sirius does not link; cuDF only forward-declares the struct. The guard skips the copy when
// Arrow's own abi.h was included first.
#ifndef ARROW_C_DEVICE_DATA_INTERFACE
#define ARROW_C_DEVICE_DATA_INTERFACE

// Spec and Documentation: https://arrow.apache.org/docs/format/CDeviceDataInterface.html

// DeviceType for the allocated memory
typedef int32_t ArrowDeviceType;  // NOLINT(modernize-use-using)

// CPU device, same as using ArrowArray directly
#define ARROW_DEVICE_CPU 1
// CUDA GPU Device
#define ARROW_DEVICE_CUDA 2
// Pinned CUDA CPU memory by cudaMallocHost
#define ARROW_DEVICE_CUDA_HOST 3
// OpenCL Device
#define ARROW_DEVICE_OPENCL 4
// Vulkan buffer for next-gen graphics
#define ARROW_DEVICE_VULKAN 7
// Metal for Apple GPU
#define ARROW_DEVICE_METAL 8
// Verilog simulator buffer
#define ARROW_DEVICE_VPI 9
// ROCm GPUs for AMD GPUs
#define ARROW_DEVICE_ROCM 10
// Pinned ROCm CPU memory allocated by hipMallocHost
#define ARROW_DEVICE_ROCM_HOST 11
// Reserved for extension
#define ARROW_DEVICE_EXT_DEV 12
// CUDA managed/unified memory allocated by cudaMallocManaged
#define ARROW_DEVICE_CUDA_MANAGED 13
// unified shared memory allocated on a oneAPI non-partitioned device.
#define ARROW_DEVICE_ONEAPI 14
// GPU support for next-gen WebGPU standard
#define ARROW_DEVICE_WEBGPU 15
// Qualcomm Hexagon DSP
#define ARROW_DEVICE_HEXAGON 16

struct ArrowDeviceArray {
  // the Allocated Array
  //
  // the buffers in the array (along with the buffers of any
  // children) are what is allocated on the device.
  struct ArrowArray array;
  // The device id to identify a specific device
  int64_t device_id;
  // The type of device which can access this memory.
  ArrowDeviceType device_type;
  // An event-like object to synchronize on if needed.
  void* sync_event;
  // Reserved bytes for future expansion.
  int64_t reserved[3];
};

#endif  // ARROW_C_DEVICE_DATA_INTERFACE

namespace sirius::ffi {

namespace {

constexpr const char* kSiriusStateKey   = "sirius_state";
constexpr duckdb::idx_t kArrowBatchSize = 1u << 20;

// DuckDB view name a plan uses to read input stream `id`.
std::string stream_view_name_of(std::uint64_t id) { return "sirius_stream_" + std::to_string(id); }

// The embedded DuckDB never loads the Sirius extension, so nothing on this path reads the
// SIRIUS_LOG_{BACKEND,DIR,LEVEL} environment the transparent path honors
// (SiriusContextExtensionCallback) — the engine would run with the noop sink and no log would
// reach the embedder. Install the same sink here when the embedder asks for one; without any
// of the variables the sink is left untouched (noop by default).
void install_log_sink_from_env()
{
  auto const* backend_env = std::getenv("SIRIUS_LOG_BACKEND");
  auto const* log_dir_env = std::getenv("SIRIUS_LOG_DIR");
  auto const* level_env   = std::getenv("SIRIUS_LOG_LEVEL");
  if (!backend_env && !log_dir_env && !level_env) { return; }
  // Serialize the complete settings update, including rollback if sink creation fails.
  std::lock_guard log_lock(duckdb::Config::logging_mutex);
  auto previous_backend = duckdb::Config::LOG_BACKEND;
  auto previous_log_dir = duckdb::Config::LOG_DIR;
  auto previous_level   = duckdb::Config::LOG_LEVEL;
  try {
    if (backend_env) { duckdb::Config::LOG_BACKEND = backend_env; }
    if (log_dir_env) { duckdb::Config::LOG_DIR = log_dir_env; }
    if (level_env) { duckdb::Config::LOG_LEVEL = level_env; }
    // With no database, an unknown backend leaves the current sink in place.
    duckdb::install_configured_log_sink(nullptr);
  } catch (...) {
    // Sink construction can throw (for example, if LOG_DIR cannot be created).
    // It happens before set_sink(), so the previous sink is still active.
    duckdb::Config::LOG_BACKEND.swap(previous_backend);
    duckdb::Config::LOG_DIR.swap(previous_log_dir);
    duckdb::Config::LOG_LEVEL.swap(previous_level);
    throw;
  }
}

double elapsed_ms(std::chrono::steady_clock::time_point since)
{
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - since)
    .count();
}

// --- Test-only capture pause seam --------------------------------------------------------------

// The installed callable is held through an owning handle so that the mutex only ever guards
// a pointer copy/swap: constructing, copying, invoking and destroying the callable (all of which
// may run user code that installs or clears hooks) happen outside the lock.
std::mutex capture_pause_mutex;
std::shared_ptr<const std::function<void()>> capture_pause_hook;

std::mutex transaction_entry_mutex;
std::shared_ptr<const std::function<void()>> transaction_entry_hook;

// Runs the installed hook (if any) outside the hook mutex, so the hook may itself install or
// clear hooks or touch the Context's thread-safe members.
void run_hook(std::mutex& mutex, std::shared_ptr<const std::function<void()>> const& slot)
{
  std::shared_ptr<const std::function<void()>> hook;
  {
    std::lock_guard lock(mutex);
    hook = slot;
  }
  if (hook) { (*hook)(); }
}

void run_capture_pause_hook() { run_hook(capture_pause_mutex, capture_pause_hook); }
void run_transaction_entry_hook() { run_hook(transaction_entry_mutex, transaction_entry_hook); }

// --- ObjectStoreConfig checks ------------------------------------------------------------------
//
// Run at put_object_store() and at the object-store factory without object-store network
// access or backend-resource creation. CA readability may access the local filesystem.
// Errors name the field and a fixed reason, never its value. Authentication, TLS and
// network failures are reported when a snapshot is used.

[[noreturn]] void invalid_field(const char* field, const char* reason)
{
  throw std::invalid_argument(std::string("ObjectStoreConfig.") + field + ": " + reason);
}

// Shape of an S3 service endpoint: value-free checks first, then the SigV4 authorizer's own
// parser, so nothing admitted here is later rejected by the parser (one-way agreement).
void check_endpoint(const std::string& endpoint)
{
  if (endpoint.empty()) { invalid_field("endpoint", "required"); }
  auto const sep = endpoint.find("://");
  if (sep == std::string::npos) {
    invalid_field("endpoint", "missing scheme (expected http:// or https://)");
  }
  std::string scheme = endpoint.substr(0, sep);
  for (auto& c : scheme) {
    c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  }
  if (scheme != "http" && scheme != "https") {
    invalid_field("endpoint", "scheme must be http or https");
  }
  for (unsigned char const c : endpoint) {
    if (c <= 0x20 || c == 0x7F) {
      invalid_field("endpoint", "must not contain control bytes or spaces");
    }
  }
  auto const remainder = std::string_view{endpoint}.substr(sep + 3);
  // A port-only authority ("https://:443") has no host either.
  if (remainder.empty() || remainder.front() == ':') { invalid_field("endpoint", "missing host"); }
  if (remainder.find_first_of("/?#") != std::string_view::npos) {
    invalid_field("endpoint", "must be scheme://host[:port] with no path, query or fragment");
  }
  if (remainder.find('@') != std::string_view::npos) {
    invalid_field("endpoint", "must not contain user-info");
  }
  // host[:port]: an optional explicit port is decimal 1..65535. An IPv6 literal keeps its colons
  // inside the brackets; the port, if any, follows "]:".
  auto port_sep = std::string_view::npos;
  if (remainder.front() == '[') {
    auto const close = remainder.find(']');
    if (close == std::string_view::npos) { invalid_field("endpoint", "unterminated IPv6 literal"); }
    if (close + 1 < remainder.size()) {
      if (remainder[close + 1] != ':') { invalid_field("endpoint", "malformed"); }
      port_sep = close + 1;
    }
  } else {
    port_sep = remainder.find(':');
  }
  if (port_sep != std::string_view::npos) {
    auto const port = remainder.substr(port_sep + 1);
    bool const digits =
      !port.empty() && port.size() <= 5 &&
      std::all_of(port.begin(), port.end(), [](char c) { return c >= '0' && c <= '9'; });
    if (!digits || std::stoi(std::string{port}) < 1 || std::stoi(std::string{port}) > 65535) {
      invalid_field("endpoint", "port must be a decimal number in 1..65535");
    }
  }
  try {
    (void)sirius::io::rest::s3::parse_endpoint(endpoint);
  } catch (cucascade::io::credential_error const&) {
    invalid_field("endpoint", "malformed");
  }
}

// "s3://bucket/" or "s3://bucket/prefix/": scheme s3, a bucket, a trailing slash, no query. The
// same rule admits a scope key to publication (put/set) and to removal (drop). A prefix no key
// can match byte-for-byte (an empty, "." or ".." segment, or a raw `%` byte) is refused
// with the same rule that refuses such keys at resolution, so a published scope is never dead.
void check_uri_prefix_shape(std::string_view prefix)
{
  constexpr std::string_view kScheme = "s3://";
  if (prefix.substr(0, kScheme.size()) != kScheme || prefix.size() == kScheme.size() ||
      prefix[kScheme.size()] == '/') {
    invalid_field("uri_prefix", "must be s3://bucket/ or s3://bucket/prefix/");
  }
  if (prefix.back() != '/') { invalid_field("uri_prefix", "must end with '/'"); }
  if (prefix.find_first_of("?#") != std::string_view::npos) {
    invalid_field("uri_prefix", "must not contain a query or fragment");
  }
  // Re-check the key part as a key: drop the mandatory trailing slash and let the shared rule
  // classify the remaining segments ("s3://bucket/" has no key and is always fine).
  auto const bucket_end = prefix.find('/', kScheme.size());
  if (bucket_end != std::string_view::npos && bucket_end + 1 < prefix.size()) {
    std::string const as_key{prefix.substr(0, prefix.size() - 1)};
    if (sirius::io::s3::key_defeats_prefix_match(as_key)) {
      invalid_field("uri_prefix",
                    "contains a segment no key can match byte-for-byte (empty, '.', '..' or "
                    "percent-encoded)");
    }
  }
}

void check_intrinsic(const ObjectStoreConfig& cfg)
{
  check_endpoint(cfg.endpoint);
  if (cfg.region.empty()) { invalid_field("region", "required"); }
  if (cfg.access_key.empty()) { invalid_field("access_key", "required"); }
  if (cfg.secret_key.empty()) { invalid_field("secret_key", "required"); }
  // The enums have a fixed underlying byte; a value outside the declared set (a C++ cast or a
  // raw bridge representation) is refused here, before backend support is consulted.
  if (cfg.transport != Transport::kAuto && cfg.transport != Transport::kHttp &&
      cfg.transport != Transport::kRdma) {
    invalid_field("transport", "must be one of Transport::kAuto, kHttp, kRdma");
  }
  if (cfg.signing_mode != SigningMode::kPresigned && cfg.signing_mode != SigningMode::kHeader) {
    invalid_field("signing_mode", "must be one of SigningMode::kPresigned, kHeader");
  }
  if (!cfg.ca_bundle_path.empty()) {
    // ifstream opens a directory on Linux; require a regular file before the readability probe.
    std::error_code ec;
    if (!std::filesystem::is_regular_file(cfg.ca_bundle_path, ec)) {
      invalid_field("ca_bundle_path", "is not a regular file");
    }
    std::ifstream bundle(cfg.ca_bundle_path);
    if (!bundle.good()) { invalid_field("ca_bundle_path", "file is not readable"); }
  }
  if (!cfg.uri_prefix.empty()) { check_uri_prefix_shape(cfg.uri_prefix); }
}

using sirius::io::s3::key_defeats_prefix_match;
using sirius::io::s3::lowercase_scheme;
using sirius::io::s3::redacted_uri;

// The published snapshots, ordered longest uri_prefix first (the default scope, empty prefix,
// last). Immutable once published: put/drop build a new set, so a captured set never changes.
using ObjectStoreScopeSet = std::vector<std::shared_ptr<ObjectStoreConfig>>;

// The snapshot serving `uri`: the first (longest) prefix the scheme-lowered URI starts with; the
// default scope matches every URI. nullptr when nothing matches. A key that cannot be matched
// byte-for-byte (an empty, "." or ".." segment, or a raw `%` byte) is refused before any
// prefix is consulted — including when only the default scope would serve it: the store or
// libcurl may normalize such a key into a published prefix's namespace, which the default scope
// must not serve. Key bytes are never rewritten here (only the scheme is case-folded) and a
// refused key is never retried, so the per-URI getter and the execution guard answer alike.
std::shared_ptr<ObjectStoreConfig> resolve_scope(const ObjectStoreScopeSet& set,
                                                 std::string_view uri)
{
  if (set.empty()) { return nullptr; }
  if (key_defeats_prefix_match(uri)) {
    throw sirius::invalid_input_exception(
      "object_store_scope: '{}' names a key segment that cannot be matched byte-for-byte "
      "against the published uri_prefix set",
      redacted_uri(uri));
  }
  auto const lowered = lowercase_scheme(uri);
  for (const auto& snapshot : set) {
    if (snapshot->uri_prefix.empty() || lowered.starts_with(snapshot->uri_prefix)) {
      return snapshot;
    }
  }
  return nullptr;
}

// A plan that reads from an object store is refused here, before DuckDB's consumer can bind the
// read: without a snapshot there is nothing to serve it with; outside the snapshot's namespace
// the read is out of scope; and until the native object-store route lands, a configured context
// refuses too rather than letting the read reach a legacy path/default route. The offending item
// is named in redacted form; no secret lookup and no network access happen. Each message starts
// with a stable reason token.
void refuse_remote_reads(const std::vector<std::string>& remote_paths,
                         const ObjectStoreScopeSet& set)
{
  if (remote_paths.empty()) { return; }
  if (set.empty()) {
    throw sirius::invalid_input_exception(
      "object_store_unconfigured: the plan reads '{}' from an object store or through an Iceberg "
      "metadata path, but this Context has no object-store snapshot (Context::put_object_store)",
      redacted_uri(remote_paths.front()));
  }
  // Every item is checked before any is served: a plan is refused whole.
  for (const auto& path : remote_paths) {
    if (!resolve_scope(set, path)) {
      throw sirius::invalid_input_exception(
        "object_store_scope: the plan reads '{}', outside every published uri_prefix",
        redacted_uri(path));
    }
  }
  throw sirius::invalid_input_exception(
    "object_store_route_unavailable: the plan reads '{}' from an object store; native "
    "object-store reads are not yet served on the FFI path",
    redacted_uri(remote_paths.front()));
}

// Options the configured IO backend cannot honor are refused rather than ignored. At this tree
// the registered backends are the Sirius stack (uring + REST) and kvikIO: no S3-over-RDMA
// backend exists, and kvikIO's remote handle consumes endpoint/region/credentials only.
void check_backend_support(const ObjectStoreConfig& cfg,
                           const sirius::scan_manager::scan_manager_config& scan_manager)
{
  if (cfg.transport == Transport::kRdma) {
    invalid_field("transport", "no S3-over-RDMA backend is registered in this build");
  }
  if (scan_manager.backend == sirius::scan_manager::io_backend::kvikio) {
    if (cfg.signing_mode != SigningMode::kPresigned) {
      invalid_field("signing_mode", "the configured kvikio backend does not honor a signing mode");
    }
    if (!cfg.ca_bundle_path.empty()) {
      invalid_field("ca_bundle_path", "the configured kvikio backend does not honor a CA bundle");
    }
  }
}

void check_object_store(const ObjectStoreConfig& cfg,
                        const sirius::scan_manager::scan_manager_config& scan_manager)
{
  check_intrinsic(cfg);
  check_backend_support(cfg, scan_manager);
}

// Lower a Substrait plan (serialized bytes, or protobuf JSON when `json`) to a bound+optimized
// DuckDB LogicalOperator. `scopes` is the set of object-store snapshots the execution captured
// when its binding began (empty = none).
sirius::exec::bound_plan lower_substrait(duckdb::Connection& conn,
                                         const std::string& plan_text,
                                         const ObjectStoreScopeSet& scopes,
                                         bool json)
{
  auto& client = *conn.context;

  // A JSON plan is parsed here and re-serialized, so it takes the same byte-range and
  // remote-read pre-pass as a binary plan. The consumer reports a bad JSON plan as a plain
  // runtime_error; parsing first makes a malformed plan an argument error, distinct from a
  // lowering failure.
  std::string serialized;
  if (json) {
    substrait::Plan parsed;
    auto const status = duckdb::google::protobuf::util::JsonStringToMessage(plan_text, &parsed);
    if (!status.ok()) {
      throw std::invalid_argument("JSON does not parse as a Substrait Plan: " + status.ToString());
    }
    if (!parsed.SerializeToString(&serialized)) {
      throw std::invalid_argument("JSON Substrait Plan could not be re-serialized");
    }
  }
  std::string const& substrait_plan = json ? serialized : plan_text;

  // Byte-ranged parquet splits ride the plan's LocalFiles items, but DuckDB's consumer and
  // parquet binding cannot carry them — extract into a per-plan state the physical plan
  // generator consumes. Always replaced (and removed when this plan has none), so a stale
  // registry can never leak a previous plan's ranges into this one. The same parse lists the
  // plan's remote reads, which are refused or scoped before anything binds them.
  client.registered_state->Remove(sirius::planner::scan_byte_ranges_state::kStateKey);
  auto inputs = sirius::planner::inspect_scan_plan_inputs(substrait_plan);
  refuse_remote_reads(inputs.remote_paths, scopes);
  if (!inputs.byte_ranges.empty()) {
    client.registered_state->Insert(
      sirius::planner::scan_byte_ranges_state::kStateKey,
      duckdb::make_shared_ptr<sirius::planner::scan_byte_ranges_state>(
        std::move(inputs.byte_ranges)));
  }

  duckdb::SubstraitToDuckDB transformer(conn.context, substrait_plan, /*json=*/false);
  auto relation = transformer.TransformPlan();

  duckdb::Planner planner(client);
  planner.CreatePlan(duckdb::make_uniq<duckdb::RelationStatement>(relation));

  auto prepared =
    duckdb::make_shared_ptr<duckdb::PreparedStatementData>(duckdb::StatementType::SELECT_STATEMENT);
  prepared->names     = planner.names;
  prepared->types     = planner.types;
  prepared->value_map = std::move(planner.value_map);

  auto logical_plan = std::move(planner.plan);
  if (duckdb::Settings::Get<duckdb::EnableOptimizerSetting>(client)) {
    duckdb::Optimizer optimizer(*planner.binder, client);
    logical_plan = optimizer.Optimize(std::move(logical_plan));
  }
  logical_plan->ResolveOperatorTypes();
  duckdb::ColumnBindingResolver resolver;
  duckdb::ColumnBindingResolver verifier(true);
  verifier.VisitOperator(*logical_plan);
  resolver.VisitOperator(*logical_plan);

  return {std::move(logical_plan), std::move(prepared)};
}

// Run `body` in a transaction on `conn`; a failed rollback does not replace body's error.
// `serial` is held throughout because every Fragment of a Context shares `conn`, and a second
// BEGIN on it fails (and invalidates the open transaction) instead of waiting.
template <typename Body>
void in_transaction(std::mutex& serial, duckdb::Connection& conn, Body&& body)
{
  run_transaction_entry_hook();
  std::lock_guard<std::mutex> lock(serial);
  conn.BeginTransaction();
  try {
    body();
  } catch (...) {
    try {
      conn.Rollback();
    } catch (...) {  // NOLINT(bugprone-empty-catch)
    }
    throw;
  }
  conn.Commit();
}

// Set while a Context is alive. The engine installs process-wide state, so only one may exist.
std::atomic<bool> g_context_alive{false};

// Claims g_context_alive for one Context and releases it on destruction.
struct live_context_claim {
  live_context_claim()
  {
    if (g_context_alive.exchange(true)) {
      throw std::logic_error("a sirius::ffi::Context already exists in this process");
    }
  }
  ~live_context_claim() { g_context_alive.store(false); }

  live_context_claim(const live_context_claim&)            = delete;
  live_context_claim& operator=(const live_context_claim&) = delete;
};

// Reject a GPU list the engine cannot bring up exactly, naming the offending id.
void validate_gpu_ids(const std::vector<int>& gpu_ids)
{
  if (gpu_ids.empty()) { throw std::invalid_argument("gpu_ids must not be empty"); }
  int device_count  = 0;
  auto const status = cudaGetDeviceCount(&device_count);
  if (status != cudaSuccess) {
    throw std::runtime_error(std::string("cudaGetDeviceCount failed: ") +
                             cudaGetErrorString(status));
  }
  std::set<int> seen;
  for (int id : gpu_ids) {
    if (id < 0) {
      throw std::invalid_argument("gpu_ids: negative device id " + std::to_string(id));
    }
    if (id >= device_count) {
      throw std::invalid_argument("gpu_ids: device id " + std::to_string(id) + " is not visible (" +
                                  std::to_string(device_count) + " visible device(s))");
    }
    if (!seen.insert(id).second) {
      throw std::invalid_argument("gpu_ids: duplicate device id " + std::to_string(id));
    }
  }
}

// Load `config_path` (or an empty `sirius:` document) and pin the topology to `gpu_ids`, with
// every listed GPU available to one query.
sirius::parsed_sirius_config config_with_gpus(const std::string& config_path,
                                              const std::vector<int>& gpu_ids)
{
  YAML::Node root;
  if (config_path.empty()) {
    root["sirius"] = YAML::Node(YAML::NodeType::Map);
  } else {
    try {
      root = YAML::LoadFile(config_path);
    } catch (const std::exception& e) {
      throw sirius::configuration_input_error(config_path + ": " + e.what());
    }
  }
  // A document without a `sirius` map is left as is, so from_node reports it.
  if (root.IsMap() && root["sirius"]) {
    if (root["sirius"].IsNull()) { root["sirius"] = YAML::Node(YAML::NodeType::Map); }
    auto sirius = root["sirius"];
    if (sirius.IsMap()) {
      if (!sirius["topology"] || sirius["topology"].IsNull()) {
        sirius["topology"] = YAML::Node(YAML::NodeType::Map);
      }
      auto topology = sirius["topology"];
      if (topology.IsMap()) {
        // num_gpus and gpu_ids are mutually exclusive.
        topology.remove("num_gpus");
        topology["gpu_ids"] = gpu_ids;
        // 0 = a query may use every active GPU.
        topology["gpus_per_query"] = 0;
      }
    }
  }
  return sirius::parsed_sirius_config::from_node(root, config_path);
}

// ---------------------------------------------------------------------------
// push_arrow helpers
// ---------------------------------------------------------------------------

// Owns one Arrow C struct and releases it on scope exit. Taking over moves the caller's struct
// and marks the caller's copy released, per the Arrow C data interface move semantics.
template <typename T>
struct owned_arrow {
  T value{};

  owned_arrow() = default;
  explicit owned_arrow(T* caller)
  {
    if (caller != nullptr) {
      value           = *caller;
      caller->release = nullptr;
    }
  }
  ~owned_arrow()
  {
    if (value.release != nullptr) { value.release(&value); }
  }

  owned_arrow(const owned_arrow&)            = delete;
  owned_arrow& operator=(const owned_arrow&) = delete;
};

// Arrow format strings push_arrow accepts (C data interface type codes).
enum class arrow_kind : std::uint8_t {
  int32,
  int64,
  float64,
  date32,
  utf8,
  large_utf8,
  utf8_view,
  decimal128,
  other
};

struct arrow_column_type {
  arrow_kind kind{arrow_kind::other};
  int precision{0};
  int scale{0};
  std::string name;  // for messages
};

arrow_column_type parse_arrow_format(const char* format)
{
  std::string const f = format == nullptr ? "" : format;
  arrow_column_type t;
  t.name = f;
  if (f == "i") {
    t = {arrow_kind::int32, 0, 0, "int32"};
  } else if (f == "l") {
    t = {arrow_kind::int64, 0, 0, "int64"};
  } else if (f == "g") {
    t = {arrow_kind::float64, 0, 0, "double"};
  } else if (f == "tdD") {
    t = {arrow_kind::date32, 0, 0, "date32"};
  } else if (f == "u") {
    t = {arrow_kind::utf8, 0, 0, "utf8"};
  } else if (f == "U") {
    t = {arrow_kind::large_utf8, 0, 0, "large_utf8"};
  } else if (f == "vu") {
    t = {arrow_kind::utf8_view, 0, 0, "string_view"};
  } else if (f.rfind("d:", 0) == 0) {
    // d:P,S or d:P,S,BITWIDTH; only the 128-bit layout is accepted.
    int precision = 0, scale = 0, bit_width = 128;
    auto const fields = std::sscanf(f.c_str(), "d:%d,%d,%d", &precision, &scale, &bit_width);
    if (fields >= 2 && bit_width == 128) {
      t = {arrow_kind::decimal128,
           precision,
           scale,
           "decimal128(" + std::to_string(precision) + "," + std::to_string(scale) + ")"};
    } else {
      t.name = "decimal" + std::to_string(bit_width) + "(" + std::to_string(precision) + "," +
               std::to_string(scale) + ")";
    }
  }
  return t;
}

// Whether an Arrow column of `from` converts to the declared type `to`.
bool arrow_converts_to(const arrow_column_type& from, const sirius::logical_type& to)
{
  switch (to.id()) {
    case sirius::type_id::INTEGER: return from.kind == arrow_kind::int32;
    case sirius::type_id::BIGINT: return from.kind == arrow_kind::int64;
    case sirius::type_id::DOUBLE: return from.kind == arrow_kind::float64;
    case sirius::type_id::DATE: return from.kind == arrow_kind::date32;
    case sirius::type_id::VARCHAR:
      return from.kind == arrow_kind::utf8 || from.kind == arrow_kind::large_utf8 ||
             from.kind == arrow_kind::utf8_view;
    case sirius::type_id::DECIMAL:
      // DuckDB stores DECIMAL(p<=4) as INT16, which has no cuDF carrier.
      return from.kind == arrow_kind::decimal128 && from.precision <= 38 &&
             to.decimal_precision() > sirius::logical_type::decimal_max_precision_int16 &&
             to.decimal_precision() <= 38;
    default: return false;
  }
}

// Upper bound on the host bytes of one Arrow column: it sizes rows 0..offset+length, not just the
// `length` rows past `offset`, so a sliced column is over-counted. The device copy is about the
// same size.
std::size_t arrow_column_bytes(const arrow_column_type& type, const ArrowArray& column)
{
  auto const rows            = static_cast<std::size_t>(column.offset + column.length);
  std::size_t const validity = (rows + 7) / 8;
  switch (type.kind) {
    case arrow_kind::int32:
    case arrow_kind::date32: return validity + 4 * rows;
    case arrow_kind::int64:
    case arrow_kind::float64: return validity + 8 * rows;
    case arrow_kind::decimal128: return validity + 16 * rows;
    case arrow_kind::utf8: {
      auto const* offsets = static_cast<const std::int32_t*>(column.buffers[1]);
      auto const chars    = offsets == nullptr ? 0 : static_cast<std::size_t>(offsets[rows]);
      return validity + 4 * (rows + 1) + chars;
    }
    case arrow_kind::large_utf8: {
      auto const* offsets = static_cast<const std::int64_t*>(column.buffers[1]);
      auto const chars    = offsets == nullptr ? 0 : static_cast<std::size_t>(offsets[rows]);
      return validity + 8 * (rows + 1) + chars;
    }
    case arrow_kind::utf8_view: {
      // Buffers: validity, views, variadic data..., variadic sizes (int64 each).
      std::size_t bytes = validity + 16 * rows;
      if (column.n_buffers >= 3) {
        auto const* sizes = static_cast<const std::int64_t*>(column.buffers[column.n_buffers - 1]);
        for (std::int64_t i = 0; sizes != nullptr && i < column.n_buffers - 3; ++i) {
          bytes += static_cast<std::size_t>(sizes[i]);
        }
      }
      return bytes;
    }
    default: return 0;
  }
}

// Whether converting `from` to `to` holds a second device copy of the column at its peak: a
// decimal rescale, rounding or narrowing cast, or cuDF's rebuild of a string_view column.
bool takes_second_copy(const arrow_column_type& from, const sirius::logical_type& to)
{
  if (from.kind == arrow_kind::utf8_view) { return true; }
  if (to.id() != sirius::type_id::DECIMAL) { return false; }
  return from.scale != static_cast<int>(to.decimal_scale()) ||
         sirius::require_cudf_type(to).id() != cudf::type_id::DECIMAL128;
}

// 10^precision - 1, the largest unscaled value of DECIMAL(precision, s).
__int128 decimal_unscaled_limit(int precision)
{
  __int128 limit = 1;
  for (int i = 0; i < precision; ++i) {
    limit *= 10;
  }
  return limit - 1;
}

std::string push_column_context(std::uint64_t stream_id,
                                std::size_t column,
                                const arrow_column_type& from,
                                const sirius::logical_type& to)
{
  return "push_arrow: stream " + std::to_string(stream_id) + " column " + std::to_string(column) +
         " (Arrow " + from.name + ", declared " + to.to_string() + ")";
}

// Convert one Arrow child column to the device carrier of its declared type.
std::unique_ptr<cudf::column> arrow_column_to_declared(const ArrowSchema& schema,
                                                       const ArrowArray& column,
                                                       std::int64_t parent_offset,
                                                       std::int64_t parent_length,
                                                       const arrow_column_type& from,
                                                       const sirius::logical_type& to,
                                                       const std::string& context,
                                                       rmm::cuda_stream_view stream,
                                                       rmm::device_async_resource_ref mr)
{
  // A child of a sliced struct batch spans the parent's rows: narrow the borrowed child to them
  // (cuDF honours ArrowArray::offset). Its null count may not hold for the narrower range, so it
  // becomes unknown (-1, cuDF counts the bitmap) unless the child has no nulls at all.
  if (parent_offset < 0 || parent_length < 0 || column.length < parent_offset + parent_length) {
    throw std::invalid_argument(context + ": the column has " + std::to_string(column.length) +
                                " rows, fewer than the batch's offset plus length");
  }
  ArrowDeviceArray host{};
  host.array = column;  // borrowed: cuDF does not release its input
  if (parent_offset != 0 || parent_length != column.length) {
    host.array.offset += parent_offset;
    host.array.length = parent_length;
    if (host.array.null_count != 0) { host.array.null_count = -1; }
  }
  host.device_id   = -1;
  host.device_type = ARROW_DEVICE_CPU;
  auto converted   = cudf::from_arrow_host_column(&schema, &host, stream, mr);

  auto const target = sirius::require_cudf_type(to);
  if (to.id() == sirius::type_id::DECIMAL) {
    // Round or check at the source scale, rescale in 128 bits, then narrow to the declared
    // carrier (decimal64 for DECIMAL(15,2), as the parquet scan produces). The check compares
    // unscaled values against 10^digits - 1 at the column's scale after rounding.
    auto const precision = static_cast<int>(to.decimal_precision());
    auto const scale     = static_cast<int>(to.decimal_scale());
    if (converted->type().id() != cudf::type_id::DECIMAL128) {
      converted = cudf::cast(converted->view(),
                             cudf::data_type{cudf::type_id::DECIMAL128, converted->type().scale()},
                             stream,
                             mr);
    }
    int digits       = precision;
    bool always_fits = false;
    if (from.scale > scale) {
      // Round half away from zero, as a DuckDB CAST does (1.2350 -> 1.24). Rounding can carry
      // into a new integer digit (9.995 -> 10.00), so the check runs after it: a source below
      // 10^(p-s) in magnitude rounds to at most 10^(p-s).
      converted =
        cudf::round_decimal(converted->view(), scale, cudf::rounding_method::HALF_UP, stream, mr);
      always_fits = (from.precision - from.scale) + scale < precision;
    } else {
      // DECIMAL(P,S) holds |x| < 10^(P-S), i.e. |unscaled| < 10^(P-S+s) at the source scale s.
      // Checked before the upscale, whose multiply by 10^(S-s) is unchecked and could wrap.
      digits      = precision - scale + from.scale;
      always_fits = from.precision <= digits;
    }
    if (!always_fits && converted->size() > converted->null_count()) {
      auto const [lo, hi]  = cudf::minmax(converted->view(), stream, mr);
      using decimal_scalar = cudf::fixed_point_scalar<numeric::decimal128>;
      auto const limit     = decimal_unscaled_limit(digits);
      auto const min_value = static_cast<decimal_scalar&>(*lo).value(stream);
      auto const max_value = static_cast<decimal_scalar&>(*hi).value(stream);
      if (min_value < -limit || max_value > limit) {
        throw std::invalid_argument(context + ": a value overflows the declared precision");
      }
    }
    cudf::data_type const wide{cudf::type_id::DECIMAL128, target.scale()};
    if (converted->type() != wide) { converted = cudf::cast(converted->view(), wide, stream, mr); }
    if (converted->type() != target) {
      converted = cudf::cast(converted->view(), target, stream, mr);
    }
  }
  if (converted->type() != target) {
    throw std::invalid_argument(context + ": converted to cuDF type " +
                                std::to_string(static_cast<int>(converted->type().id())) +
                                ", expected " + std::to_string(static_cast<int>(target.id())));
  }
  return converted;
}

}  // namespace

// PIMPL: holds the engine + embedded DuckDB using DuckDB's own smart pointers
// (duckdb::shared_ptr, so the SiriusContext can register as a ClientContextState).
struct Context::Impl {
  // First member: claimed before anything is brought up, released after everything is torn down.
  live_context_claim claim;
  duckdb::shared_ptr<duckdb::SiriusContext> context;
  duckdb::unique_ptr<duckdb::DuckDB> db;
  duckdb::unique_ptr<duckdb::Connection> conn;
  // Serializes transactions on `conn`; see in_transaction().
  std::mutex conn_mutex;
  // The published scope set, replaced as a whole under its own mutex (copy-on-write). An
  // execution captures the current set when its binding begins, inside the connection
  // transaction; object-store I/O routing is not implemented here. Writers additionally hold
  // object_store_update_mutex across copy, edit and publish, so concurrent put/drop compose
  // like sequential ones; captures and getters never take it. Lock order: update, then
  // object_store_mutex; neither is held while conn_mutex is taken.
  std::mutex object_store_update_mutex;
  mutable std::mutex object_store_mutex;
  std::shared_ptr<const ObjectStoreScopeSet> object_store =
    std::make_shared<const ObjectStoreScopeSet>();

  std::shared_ptr<const ObjectStoreScopeSet> capture_object_store() const
  {
    std::lock_guard lock(object_store_mutex);
    return object_store;
  }

  // Replace the publication by `make(current)`; `make` returns null to leave it unchanged.
  // The retired set is released only after both locks are gone, and callers keep an owner of
  // any incoming configuration outside this call (`make` works on copies), so a caller-supplied
  // deleter can never run under a mutex a getter or another writer takes, neither for a retired
  // set nor for a candidate whose construction failed. Returns whether a new set was published.
  template <typename Make>
  bool update_object_store(Make&& make)
  {
    std::shared_ptr<const ObjectStoreScopeSet> retired;
    {
      std::lock_guard update(object_store_update_mutex);
      std::shared_ptr<const ObjectStoreScopeSet> next = make(*capture_object_store());
      if (!next) { return false; }
      std::lock_guard lock(object_store_mutex);
      object_store.swap(next);
      retired = std::move(next);
    }
    return true;
  }

  // A sorted copy of `current` with `key` replaced by `cfg` (or removed when null).
  static std::shared_ptr<const ObjectStoreScopeSet> with_scope(
    const ObjectStoreScopeSet& current,
    std::string_view key,
    std::shared_ptr<ObjectStoreConfig> cfg)
  {
    auto next = std::make_shared<ObjectStoreScopeSet>(current);
    std::erase_if(*next, [&](const auto& s) { return s->uri_prefix == key; });
    if (cfg) { next->push_back(std::move(cfg)); }
    std::stable_sort(next->begin(), next->end(), [](const auto& a, const auto& b) {
      return a->uri_prefix.size() > b->uri_prefix.size();
    });
    return next;
  }

  // Context::execute_substrait / execute_substrait_json.
  void execute(const std::string& plan, bool json, std::uintptr_t out_stream_addr);

  // Serializes use of upload_stream: a Fragment::push_arrow batch binds its GPU reservation to
  // the stream from attach to reset, so two batches cannot convert on it at once.
  std::mutex upload_mutex;
  // Long-lived because the uploaded columns free their memory on the stream they were allocated
  // on. Every Fragment (and so every pushed batch) is gone before the Context is destroyed.
  std::unique_ptr<rmm::cuda_stream> upload_stream;

  void bring_up(const sirius::parsed_sirius_config& config)
  {
    install_log_sink_from_env();
    context = duckdb::make_shared_ptr<duckdb::SiriusContext>();
    context->initialize(config);

    // Substrait lowering uses core functions and resolves local_files reads to parquet_scan.
    db = duckdb::make_uniq<duckdb::DuckDB>(nullptr);
    db->LoadStaticExtension<duckdb::CoreFunctionsExtension>();
    db->LoadStaticExtension<duckdb::ParquetExtension>();
    // Cache parquet footers across binds. The Substrait consumer builds the plan through the
    // Relation API, which re-binds the whole subtree at every level, so a read of one file is
    // bound once per operator above it; with the cache off each bind re-parses the footer and
    // re-derives the column statistics (~0.5 s per bind for a 25 GB, 5k-row-group TPC-H SF100
    // lineitem: Q21 spent 10 s lowering against 4.6 s executing). Set the option at the
    // database level so every connection on this private DuckDB instance inherits it.
    // This DuckDB instance is private to the engine, and the cache validates file mtimes.
    duckdb::DBConfig::GetConfig(*db->instance)
      .SetOptionByName("parquet_metadata_cache", duckdb::Value::BOOLEAN(true));
    conn = duckdb::make_uniq<duckdb::Connection>(*db);
    // Register the engine on the connection and disable DuckDB optimizer rewrites this
    // no-fallback FFI path cannot safely execute.
    auto& client = *conn->context;
    client.registered_state->Insert(kSiriusStateKey, context);
    // Per-connection Sirius state (guard depths, capture bookkeeping) for the
    // embedded connection, mirroring OnConnectionOpened on the transparent path.
    client.registered_state->Insert("sirius_connection_state",
                                    duckdb::make_shared_ptr<duckdb::SiriusConnectionState>());

    // Fragment bind path: register catalog + sirius_stream_source before any plan binds.
    client.registered_state->Insert(sirius::exec::stream_bind_catalog::kStateKey,
                                    duckdb::make_shared_ptr<sirius::exec::stream_bind_catalog>());
    sirius::exec::register_stream_source_function(*db->instance);
    duckdb::Settings::Set<duckdb::EnableOptimizerSetting>(
      client, duckdb::SetScope::LOCAL, duckdb::Value::BOOLEAN(true));
    auto& disabled = duckdb::DBConfig::GetConfig(client).options.disabled_optimizers;
    disabled.insert(duckdb::OptimizerType::IN_CLAUSE);
    disabled.insert(duckdb::OptimizerType::COMPRESSED_MATERIALIZATION);
    disabled.insert(sirius::planner::unsupported_optimizers.begin(),
                    sirius::planner::unsupported_optimizers.end());
    // Keep this FFI-only restriction until its no-fallback execution path has
    // dedicated GPU_VALUES coverage.
    disabled.insert(duckdb::OptimizerType::STATISTICS_PROPAGATION);
    disabled.insert(duckdb::OptimizerType::COLUMN_LIFETIME);
    // Rewrites an ORDER BY ... LIMIT parquet scan into a semi-join on virtual
    // file_index/file_row_number columns the GPU scan drops.
    disabled.insert(duckdb::OptimizerType::LATE_MATERIALIZATION);
  }
};

Context::Context() : impl_(std::make_unique<Impl>())
{
  sirius::parsed_sirius_config config;
  impl_->bring_up(config);
}

Context::Context(const std::string& config_path) : impl_(std::make_unique<Impl>())
{
  auto config = sirius::parsed_sirius_config::from_file(config_path);
  impl_->bring_up(config);
}

Context::Context(const std::string& config_path, const std::vector<int>& gpu_ids)
  : impl_(std::make_unique<Impl>())
{
  validate_gpu_ids(gpu_ids);
  auto config = config_with_gpus(config_path, gpu_ids);
  impl_->bring_up(config);
}

Context::Context(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}

std::shared_ptr<ObjectStoreConfig> Context::object_store_config_for(std::string_view uri) const
{
  auto const set = impl_->capture_object_store();
  return resolve_scope(*set, uri);
}

void Context::put_object_store(std::shared_ptr<ObjectStoreConfig> cfg) const
{
  if (!cfg) { throw std::invalid_argument("object_store: put_object_store requires a snapshot"); }
  check_object_store(*cfg, impl_->context->get_config().get_scan_manager_config());
  std::string const key = cfg->uri_prefix;
  impl_->update_object_store(
    [&](const ObjectStoreScopeSet& current) { return Impl::with_scope(current, key, cfg); });
  SIRIUS_LOG_INFO("[sirius_ffi] object store snapshot published for {} scope",
                  key.empty() ? "the default" : "a prefixed");
}

void Context::drop_object_store(std::string_view uri_prefix) const
{
  if (!uri_prefix.empty()) { check_uri_prefix_shape(uri_prefix); }
  bool const dropped = impl_->update_object_store(
    [&](const ObjectStoreScopeSet& current) -> std::shared_ptr<const ObjectStoreScopeSet> {
      bool const present = std::any_of(
        current.begin(), current.end(), [&](const auto& s) { return s->uri_prefix == uri_prefix; });
      return present ? Impl::with_scope(current, uri_prefix, nullptr) : nullptr;
    });
  if (dropped) {
    SIRIUS_LOG_INFO("[sirius_ffi] object store snapshot dropped for {} scope",
                    uri_prefix.empty() ? "the default" : "a prefixed");
  }
}

std::shared_ptr<ObjectStoreConfig> ObjectStoreConfig::with_credentials(
  const std::string& new_access_key,
  const std::string& new_secret_key,
  const std::string& new_session_token) const
{
  return std::make_shared<ObjectStoreConfig>(ObjectStoreConfig{.endpoint       = endpoint,
                                                               .region         = region,
                                                               .access_key     = new_access_key,
                                                               .secret_key     = new_secret_key,
                                                               .session_token  = new_session_token,
                                                               .transport      = transport,
                                                               .signing_mode   = signing_mode,
                                                               .ca_bundle_path = ca_bundle_path,
                                                               .uri_prefix     = uri_prefix});
}

// Defined here, where the heavy types are complete: destroying `impl_` tears down
// the embedded DuckDB and the initialized engine.
Context::~Context() = default;

void Context::execute_substrait(const std::string& plan, std::uintptr_t out_stream_addr)
{
  impl_->execute(plan, /*json=*/false, out_stream_addr);
}

void Context::execute_substrait_json(const std::string& json_plan, std::uintptr_t out_stream_addr)
{
  impl_->execute(json_plan, /*json=*/true, out_stream_addr);
}

void Context::Impl::execute(const std::string& plan, bool json, std::uintptr_t out_stream_addr)
{
  auto& client = *conn->context;

  // Binding (catalog lookups), optimization, and GPU execution all need an active
  // transaction: scans read DuckDB MVCC state through it. GPU execution is eager (the result
  // is materialized), so the transaction can close before the Arrow stream is consumed.
  duckdb::unique_ptr<duckdb::QueryResult> result;
  // Phase timings (lowering / physical planning / GPU execution), logged per query: the embedder
  // only sees the total, and the query window in the telemetry covers execution alone.
  double lower_ms = 0, plan_ms = 0, execute_ms = 0;
  std::shared_ptr<const ObjectStoreScopeSet> snapshot;
  in_transaction(conn_mutex, *conn, [&] {
    // Captured once the transaction is held and before any binding consumes credentials: a
    // call still queued before this boundary may observe a later publication.
    snapshot = capture_object_store();
    run_capture_pause_hook();
    // The same result path as a zero-output Fragment.
    sirius::exec::fragment_spec spec;
    spec.plan_source = [&](duckdb::ClientContext&) {
      auto const lower_started = std::chrono::steady_clock::now();
      auto bound               = lower_substrait(*conn, plan, *snapshot, json);
      lower_ms                 = elapsed_ms(lower_started);
      return bound;
    };
    sirius::exec::streaming_fragment fragment(client, std::move(spec));
    auto const plan_started = std::chrono::steady_clock::now();
    fragment.build();
    plan_ms = elapsed_ms(plan_started) - lower_ms;

    auto const execute_started = std::chrono::steady_clock::now();
    fragment.run();
    result     = fragment.take_result();
    execute_ms = elapsed_ms(execute_started);
  });
  SIRIUS_LOG_INFO(
    "[sirius_ffi] execute_substrait: lower {:.1f} ms, plan {:.1f} ms, execute {:.1f} ms",
    lower_ms,
    plan_ms,
    execute_ms);

  sirius::exec::export_arrow_result(
    std::move(result), *reinterpret_cast<ArrowArrayStream*>(out_stream_addr), kArrowBatchSize);
}

std::unique_ptr<Context> make_context() { return std::make_unique<Context>(); }

std::unique_ptr<Context> make_context_from_config(const std::string& config_path)
{
  return std::make_unique<Context>(config_path);
}

std::unique_ptr<Context> make_context_from_config(const std::string& config_path,
                                                  std::shared_ptr<ObjectStoreConfig> cfg)
{
  // The snapshot is checked against the parsed configuration before bring_up(), so a rejected
  // snapshot never creates engine state.
  auto config = config_path.empty() ? sirius::parsed_sirius_config{}
                                    : sirius::parsed_sirius_config::from_file(config_path);
  if (cfg) { check_object_store(*cfg, config.get_scan_manager_config()); }
  auto impl = std::make_unique<Context::Impl>();
  impl->bring_up(config);
  if (cfg) {
    auto set = std::make_shared<ObjectStoreScopeSet>();
    set->push_back(std::move(cfg));
    impl->object_store = std::move(set);
  }
  return std::unique_ptr<Context>(new Context(std::move(impl)));
}

std::unique_ptr<Context> make_context_with_gpus(const std::vector<int>& gpu_ids,
                                                const std::string& config_path)
{
  return std::make_unique<Context>(config_path, gpu_ids);
}

std::unique_ptr<std::vector<int>> Context::active_gpu_ids() const
{
  return std::make_unique<std::vector<int>>(impl_->context->active_gpu_ids());
}

// ---------------------------------------------------------------------------
// Fragment
// ---------------------------------------------------------------------------

// PIMPL around one streaming_fragment.
struct Fragment::Impl {
  explicit Impl(Context::Impl& ctx) : ctx(ctx) {}

  Context::Impl& ctx;

  // An input stream declared before build(). type_names are parsed at build(), inside a
  // transaction, because parsing may need a catalog lookup.
  struct declared_input {
    std::vector<std::string> names;
    std::vector<std::string> type_names;
    std::set<sirius::exec::sender_id_t> expected_senders;
    std::optional<std::uint64_t> estimated_rows;
  };

  std::map<sirius::exec::stream_id_t, declared_input> inputs;
  std::vector<sirius::exec::stream_id_t> outputs;
  bool broadcast_outputs{false};
  std::vector<int> hash_key_columns;

  // One streaming_fragment for both terminals. Empty outputs is a RESULT_COLLECTOR.
  std::unique_ptr<sirius::exec::streaming_fragment> fragment;
  // Scope set captured for this execution. An empty set is unconfigured; a null handle
  // means no capture has been stored.
  std::shared_ptr<const ObjectStoreScopeSet> object_store;

  // Fragment::build / build_json.
  void build(const std::string& substrait_plan, bool json);

  // Fragment::push_arrow, after the caller's stream is taken over.
  std::size_t push_arrow(std::uint64_t stream_id, ArrowArrayStream& input, std::uint32_t sender_id);

  // Set when a push_arrow() failed after pushing at least one batch: that input holds a partial
  // stream and its sender is still open, so closing or running would silently compute over part
  // of the input, and a retry would duplicate batches. Guarded by push_failure_mutex.
  mutable std::mutex push_failure_mutex;
  std::string push_failure;

  void record_push_failure(std::string failure)
  {
    std::lock_guard<std::mutex> lock(push_failure_mutex);
    if (push_failure.empty()) { push_failure = std::move(failure); }
  }

  void require_no_failed_push(const char* what) const
  {
    std::lock_guard<std::mutex> lock(push_failure_mutex);
    if (!push_failure.empty()) {
      throw std::logic_error(std::string("Fragment: ") + what + " after an earlier failure (" +
                             push_failure + "); discard this Fragment");
    }
  }

  void require_not_built(const char* what) const
  {
    if (fragment) {
      throw sirius::invalid_input_exception(std::string("Fragment: ") + what +
                                            " must be called before build()");
    }
  }

  void require_built(const char* what) const
  {
    if (!fragment) {
      throw sirius::invalid_input_exception(std::string("Fragment: build() must run before ") +
                                            what);
    }
  }

  std::map<sirius::exec::stream_id_t, sirius::exec::stream_input_spec> resolve_inputs() const
  {
    std::map<sirius::exec::stream_id_t, sirius::exec::stream_input_spec> resolved;
    for (const auto& [id, declared] : inputs) {
      sirius::exec::stream_input_spec spec;
      spec.names = declared.names;
      spec.types.reserve(declared.type_names.size());
      for (const auto& type_name : declared.type_names) {
        spec.types.push_back(
          sirius::from_duckdb(duckdb::TransformStringToLogicalType(type_name, *ctx.conn->context)));
      }
      spec.expected_senders = declared.expected_senders;
      if (spec.expected_senders.empty()) { spec.expected_senders.insert(0); }
      spec.estimated_rows = declared.estimated_rows;
      resolved.emplace(id, std::move(spec));
    }
    return resolved;
  }

  // CREATE OR REPLACE VIEW sirius_stream_<id> AS SELECT * FROM sirius_stream_source(<id>)
  // Needs an open transaction, and the ids declared in the stream_bind_catalog so the view's
  // SELECT binds: call it from the plan source, which streaming_fragment::build() runs after
  // declaring them.
  void create_stream_views()
  {
    for (const auto& [id, _] : inputs) {
      const auto view_name = stream_view_name_of(id);
      const auto sql       = "CREATE OR REPLACE VIEW main." + view_name + " AS SELECT * FROM " +
                       std::string(sirius::exec::kStreamSourceFunctionName) + "(" +
                       std::to_string(id) + ")";
      auto res = ctx.conn->Query(sql);
      if (res->HasError()) { res->ThrowError(); }
    }
  }
};

Fragment::Fragment(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}

Fragment::~Fragment() = default;

void Fragment::declare_input_column(std::uint64_t stream_id,
                                    const std::string& name,
                                    const std::string& type)
{
  impl_->require_not_built("declare_input_column");
  auto& d = impl_->inputs[stream_id];
  d.names.push_back(name);
  d.type_names.push_back(type);
}

void Fragment::declare_input_sender(std::uint64_t stream_id, std::uint32_t sender_id)
{
  impl_->require_not_built("declare_input_sender");
  impl_->inputs[stream_id].expected_senders.insert(sender_id);
}

void Fragment::declare_input_cardinality(std::uint64_t stream_id, std::uint64_t rows)
{
  impl_->require_not_built("declare_input_cardinality");
  impl_->inputs[stream_id].estimated_rows = rows;
}

void Fragment::declare_output(std::uint64_t stream_id)
{
  impl_->require_not_built("declare_output");
  auto& outs = impl_->outputs;
  if (std::find(outs.begin(), outs.end(), stream_id) != outs.end()) {
    throw sirius::invalid_input_exception("Fragment: duplicate output stream id " +
                                          std::to_string(stream_id));
  }
  outs.push_back(stream_id);
}

void Fragment::declare_output_broadcast()
{
  impl_->require_not_built("declare_output_broadcast");
  if (!impl_->hash_key_columns.empty()) {
    throw sirius::invalid_input_exception(
      "Fragment: broadcast and hash-partitioned output are mutually exclusive");
  }
  impl_->broadcast_outputs = true;
}

void Fragment::declare_output_hash_key(std::uint32_t column_index)
{
  impl_->require_not_built("declare_output_hash_key");
  if (impl_->broadcast_outputs) {
    throw sirius::invalid_input_exception(
      "Fragment: broadcast and hash-partitioned output are mutually exclusive");
  }
  impl_->hash_key_columns.push_back(static_cast<int>(column_index));
}

void Fragment::build(const std::string& substrait_plan) { impl_->build(substrait_plan, false); }

void Fragment::build_json(const std::string& json_plan) { impl_->build(json_plan, true); }

void Fragment::Impl::build(const std::string& substrait_plan, bool json)
{
  require_not_built("build");

  std::unique_ptr<sirius::exec::streaming_fragment> built;
  // Type-name parsing, CREATE VIEW, and Substrait lowering all need an active transaction. A
  // failure rolls back the views, so a half-declared fragment leaves nothing behind.
  // The attempt owns its capture and its partial fragment: both outlive the transaction below
  // and are committed to the Fragment only after it succeeds, so a failed attempt never leaves
  // a stored capture behind and nothing captured earlier is released under conn_mutex.
  std::shared_ptr<const ObjectStoreScopeSet> captured;
  in_transaction(ctx.conn_mutex, *ctx.conn, [&] {
    // Captured once the transaction is held and before any binding consumes credentials.
    captured = ctx.capture_object_store();
    run_capture_pause_hook();
    sirius::exec::fragment_spec spec;
    spec.inputs      = resolve_inputs();
    spec.outputs     = outputs;
    spec.plan_source = [this, &substrait_plan, json, captured](duckdb::ClientContext&) {
      create_stream_views();
      return lower_substrait(*ctx.conn, substrait_plan, *captured, json);
    };
    // streaming_fragment rejects a partition mode on fewer than two outputs.
    if (broadcast_outputs) {
      sirius::op::partition_spec broadcast;
      broadcast.mode    = sirius::op::partition_mode::broadcast;
      spec.partitioning = std::move(broadcast);
    } else if (!hash_key_columns.empty()) {
      // key_cast_types left empty. streaming_fragment::build() fills them from output types.
      sirius::op::partition_spec hash;
      hash.mode         = sirius::op::partition_mode::hash;
      hash.key_columns  = hash_key_columns;
      spec.partitioning = std::move(hash);
    }

    built = std::make_unique<sirius::exec::streaming_fragment>(*ctx.conn->context, std::move(spec));
    built->build();
  });
  object_store = std::move(captured);
  fragment     = std::move(built);
}

std::size_t Fragment::Impl::push_arrow(std::uint64_t stream_id,
                                       ArrowArrayStream& input,
                                       std::uint32_t sender_id)
{
  if (!fragment) { throw std::logic_error("Fragment: build() must run before push_arrow()"); }
  if (!fragment->accepts_input()) {
    throw std::logic_error("Fragment: push_arrow() must be called before run()");
  }
  require_no_failed_push("push_arrow()");
  auto const* declared = fragment->find_input(stream_id);
  if (declared == nullptr) {
    throw std::invalid_argument("push_arrow: input stream " + std::to_string(stream_id) +
                                " was never declared on this fragment");
  }
  if (declared->expected_senders.count(sender_id) == 0) {
    throw std::invalid_argument("push_arrow: sender " + std::to_string(sender_id) +
                                " is not in the expected set for input stream " +
                                std::to_string(stream_id));
  }
  if (input.release == nullptr || input.get_schema == nullptr || input.get_next == nullptr) {
    throw std::invalid_argument("push_arrow: the ArrowArrayStream is released or incomplete");
  }
  auto const last_error = [&input]() -> std::string {
    char const* message = input.get_last_error != nullptr ? input.get_last_error(&input) : nullptr;
    return message != nullptr ? message : "no error message";
  };

  owned_arrow<ArrowSchema> schema;
  if (input.get_schema(&input, &schema.value) != 0) {
    throw std::runtime_error("push_arrow: get_schema failed: " + last_error());
  }
  auto const& types = declared->types;
  if (static_cast<std::size_t>(schema.value.n_children) != types.size()) {
    throw std::invalid_argument("push_arrow: stream " + std::to_string(stream_id) + " declares " +
                                std::to_string(types.size()) +
                                " columns but the Arrow stream has " +
                                std::to_string(schema.value.n_children));
  }
  std::vector<arrow_column_type> columns;
  std::vector<std::string> contexts;
  columns.reserve(types.size());
  for (std::size_t i = 0; i < types.size(); ++i) {
    columns.push_back(parse_arrow_format(schema.value.children[i]->format));
    contexts.push_back(push_column_context(stream_id, i, columns.back(), types[i]));
    if (!arrow_converts_to(columns.back(), types[i])) {
      throw std::invalid_argument(contexts.back() + ": unconvertible type");
    }
  }
  if (fragment->input_sender_closed(stream_id, sender_id)) {
    throw std::runtime_error("push_arrow: input stream " + std::to_string(stream_id) +
                             " already ended for sender " + std::to_string(sender_id));
  }

  if (ctx.context->active_gpu_ids().empty()) {
    throw std::runtime_error("push_arrow: the engine has no active GPU");
  }
  auto& space = fragment->input_memory_space();
  rmm::cuda_set_device_raii device_guard{rmm::cuda_device_id{space.get_device_id()}};
  auto const mr = space.get_default_allocator();

  std::size_t pushed = 0;
  try {
    for (;;) {
      owned_arrow<ArrowArray> batch;
      if (input.get_next(&input, &batch.value) != 0) {
        throw std::runtime_error("push_arrow: get_next failed: " + last_error());
      }
      if (batch.value.release == nullptr) { break; }
      if (static_cast<std::size_t>(batch.value.n_children) != types.size()) {
        throw std::invalid_argument("push_arrow: stream " + std::to_string(stream_id) +
                                    " batch has " + std::to_string(batch.value.n_children) +
                                    " columns, the schema " + std::to_string(types.size()));
      }

      // Charge the upload to a reservation on the target GPU: the host bytes for the copy, twice
      // for a column whose conversion holds a second copy (see takes_second_copy).
      std::size_t bytes = 0;
      for (std::size_t i = 0; i < types.size(); ++i) {
        auto const column_bytes = arrow_column_bytes(columns[i], *batch.value.children[i]);
        bytes += takes_second_copy(columns[i], types[i]) ? 2 * column_bytes : column_bytes;
      }
      // Reserved before taking the upload lock, which only guards the shared upload stream.
      auto reservation = space.make_reservation(std::max<std::size_t>(bytes, 1));

      std::shared_ptr<cucascade::data_batch> data;
      {
        std::lock_guard<std::mutex> upload_lock(ctx.upload_mutex);
        if (!ctx.upload_stream) { ctx.upload_stream = std::make_unique<rmm::cuda_stream>(); }
        auto const stream = ctx.upload_stream->view();
        auto* allocator   = reservation->get_memory_resource_of<cucascade::memory::Tier::GPU>();
        if (allocator == nullptr ||
            !allocator->attach_reservation_to_tracker(stream, std::move(reservation))) {
          throw std::runtime_error("push_arrow: failed to bind the upload to its GPU reservation");
        }
        try {
          std::vector<std::unique_ptr<cudf::column>> converted;
          converted.reserve(types.size());
          for (std::size_t i = 0; i < types.size(); ++i) {
            converted.push_back(arrow_column_to_declared(*schema.value.children[i],
                                                         *batch.value.children[i],
                                                         batch.value.offset,
                                                         batch.value.length,
                                                         columns[i],
                                                         types[i],
                                                         contexts[i],
                                                         stream,
                                                         mr));
          }
          data = sirius::make_data_batch(cudf::table(std::move(converted)),
                                         space,
                                         stream,
                                         sirius::telemetry::batch_telemetry_info{});
          // Publish only finished data. Same-GPU consumers read a batch already in their memory
          // space without waiting on its writer event; Sirius relies on producers syncing before
          // they publish (as gpu_pipeline_task does). The conversions above are only enqueued on
          // the upload stream.
          stream.synchronize();
        } catch (...) {
          allocator->reset_stream_reservation(stream);
          throw;
        }
        allocator->reset_stream_reservation(stream);
      }

      if (!fragment->push_input(stream_id, std::move(data))) {
        throw std::runtime_error("push_arrow: input stream " + std::to_string(stream_id) +
                                 " refused a batch; it had already ended");
      }
      ++pushed;
    }
    fragment->close_input(stream_id, sender_id);
  } catch (const std::exception& e) {
    if (pushed > 0) {
      record_push_failure("push_arrow into input stream " + std::to_string(stream_id) +
                          " (sender " + std::to_string(sender_id) + ") failed after " +
                          std::to_string(pushed) + " batch(es): " + e.what());
    }
    throw;
  } catch (...) {
    if (pushed > 0) {
      record_push_failure("push_arrow into input stream " + std::to_string(stream_id) +
                          " (sender " + std::to_string(sender_id) + ") failed after " +
                          std::to_string(pushed) + " batch(es)");
    }
    throw;
  }
  return pushed;
}

std::size_t Fragment::push_arrow(std::uint64_t stream_id,
                                 std::uintptr_t arrow_array_stream_addr,
                                 std::uint32_t sender_id)
{
  // Take the stream over before any check, so the caller's copy is released on every path.
  owned_arrow<ArrowArrayStream> input(reinterpret_cast<ArrowArrayStream*>(arrow_array_stream_addr));
  if (arrow_array_stream_addr == 0) {
    throw std::invalid_argument("push_arrow: null ArrowArrayStream address");
  }
  return impl_->push_arrow(stream_id, input.value, sender_id);
}

std::size_t Fragment::relay_from(Fragment& source,
                                 std::uint64_t source_stream_id,
                                 std::uint64_t input_stream_id,
                                 std::uint32_t sender_id)
{
  impl_->require_built("relay_from()");
  impl_->require_no_failed_push("relay_from()");
  if (!source.impl_->fragment) {
    throw sirius::invalid_input_exception(
      "Fragment: relay_from() requires the source fragment to have been built");
  }
  return impl_->fragment->relay_from(
    *source.impl_->fragment, source_stream_id, input_stream_id, sender_id);
}

void Fragment::close_input(std::uint64_t stream_id, std::uint32_t sender_id)
{
  impl_->require_built("close_input()");
  impl_->require_no_failed_push("close_input()");
  impl_->fragment->close_input(stream_id, sender_id);
}

void Fragment::run()
{
  impl_->require_built("run()");
  impl_->require_no_failed_push("run()");
  // Scans read DuckDB MVCC state through the active transaction.
  in_transaction(impl_->ctx.conn_mutex, *impl_->ctx.conn, [&] { impl_->fragment->run(); });
}

void Fragment::result_to_arrow(std::uintptr_t out_stream_addr)
{
  impl_->require_built("result_to_arrow()");
  auto result = impl_->fragment->take_result();
  sirius::exec::export_arrow_result(
    std::move(result), *reinterpret_cast<ArrowArrayStream*>(out_stream_addr), kArrowBatchSize);
}

std::size_t Fragment::output_batch_count(std::uint64_t stream_id) const
{
  if (!impl_->fragment) { return 0; }
  return impl_->fragment->output_batch_count(stream_id);
}

std::uint64_t Fragment::output_row_count(std::uint64_t stream_id) const
{
  impl_->require_built("output_row_count()");
  return impl_->fragment->output_row_count(stream_id);
}

std::unique_ptr<std::vector<std::string>> Fragment::output_types() const
{
  impl_->require_built("output_types()");
  if (impl_->fragment->is_result()) {
    throw sirius::invalid_input_exception(
      "Fragment: output_types() is only valid on an intermediate fragment with output streams");
  }
  auto types = std::make_unique<std::vector<std::string>>();
  types->reserve(impl_->fragment->sink_types().size());
  for (const auto& type : impl_->fragment->sink_types()) {
    types->push_back(type.to_string());
  }
  return types;
}

std::unique_ptr<Fragment> make_fragment(Context& context)
{
  return std::unique_ptr<Fragment>(new Fragment(std::make_unique<Fragment::Impl>(*context.impl_)));
}

std::unique_ptr<std::string> stream_view_name(std::uint64_t stream_id)
{
  return std::make_unique<std::string>(stream_view_name_of(stream_id));
}

namespace testing {

void set_capture_pause_hook(std::function<void()> hook)
{
  std::shared_ptr<const std::function<void()>> replacement;
  if (hook) { replacement = std::make_shared<const std::function<void()>>(std::move(hook)); }
  {
    std::lock_guard lock(capture_pause_mutex);
    capture_pause_hook.swap(replacement);
  }
  // `replacement` now owns the retired callable and releases it here, after the lock.
}

void set_transaction_entry_hook(std::function<void()> hook)
{
  auto next = hook ? std::make_shared<const std::function<void()>>(std::move(hook)) : nullptr;
  std::shared_ptr<const std::function<void()>> retired;
  {
    std::lock_guard lock(transaction_entry_mutex);
    retired = std::exchange(transaction_entry_hook, std::move(next));
  }
}

}  // namespace testing

}  // namespace sirius::ffi
