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

#include "config.hpp"                              // duckdb::Config::LOG_*
#include "core_functions_extension.hpp"            // duckdb::CoreFunctionsExtension
#include "cudf/cudf_utils.hpp"                     // sirius::require_cudf_type
#include "data/data_batch_utils.hpp"               // sirius::make_data_batch
#include "data/sirius_converter_registry.hpp"      // sirius::converter_registry
#include "duckdb/common/allocator.hpp"             // duckdb::Allocator
#include "duckdb/common/arrow/arrow.hpp"           // ArrowArray, ArrowSchema, ArrowArrayStream
#include "duckdb/common/enums/optimizer_type.hpp"  // duckdb::OptimizerType
#include "duckdb/common/error_data.hpp"            // duckdb::ErrorData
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

#include <cudf/column/column.hpp>
#include <cudf/interop.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/reduction.hpp>
#include <cudf/round.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/strings/strings_column_view.hpp>
#include <cudf/table/table.hpp>
#include <cudf/unary.hpp>
#include <cudf/utilities/default_stream.hpp>
#include <cudf/utilities/error.hpp>
#include <cudf/utilities/traits.hpp>

#include <rmm/cuda_device.hpp>
#include <rmm/cuda_stream.hpp>
#include <rmm/error.hpp>
#include <rmm/resource_ref.hpp>

#include <cuda_runtime_api.h>

#include <cucascade/error.hpp>         // cucascade::cuda_error
#include <cucascade/io/io_errors.hpp>  // cucascade::io::credential_error
#include <cucascade/memory/error.hpp>  // cucascade::memory::cucascade_out_of_memory
#include <cucascade/memory/fixed_size_host_memory_resource.hpp>
#include <cucascade/memory/reservation_aware_resource_adaptor.hpp>
#include <google/protobuf/util/json_util.h>  // DuckDB-vendored: duckdb::google::protobuf
#include <substrait/plan.pb.h>
#include <unistd.h>  // sysconf
#include <yaml-cpp/yaml.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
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

// Serialized Substrait `Plan` bytes of `plan_text` (protobuf JSON when `json`, else the bytes
// themselves). The consumer reports a bad JSON plan as a plain runtime_error; parsing first
// makes a malformed plan an argument error, distinct from a lowering failure.
std::string serialized_plan_of(const std::string& plan_text, bool json)
{
  if (!json) { return plan_text; }
  substrait::Plan parsed;
  auto const status = duckdb::google::protobuf::util::JsonStringToMessage(plan_text, &parsed);
  if (!status.ok()) {
    throw std::invalid_argument("JSON does not parse as a Substrait Plan: " + status.ToString());
  }
  std::string serialized;
  if (!parsed.SerializeToString(&serialized)) {
    throw std::invalid_argument("JSON Substrait Plan could not be re-serialized");
  }
  return serialized;
}

// Embedder-declared row-group selections of one plan, keyed by path as declared.
using row_group_selections = std::map<std::string, std::vector<std::int32_t>>;

// Install the per-plan scan inputs the physical plan generator consumes: byte-ranged parquet
// splits (which ride the plan's LocalFiles items, but DuckDB's consumer and parquet binding
// cannot carry them) and embedder-declared row-group selections. Always replaced (and removed
// when this plan has none), so a stale registry can never leak a previous plan's inputs into
// this one. Remote reads are refused or scoped first, before anything binds them.
void install_scan_inputs(duckdb::ClientContext& client,
                         const sirius::planner::scan_plan_inputs& inputs,
                         const row_group_selections& row_groups,
                         const ObjectStoreScopeSet& scopes)
{
  client.registered_state->Remove(sirius::planner::scan_byte_ranges_state::kStateKey);
  client.registered_state->Remove(sirius::planner::scan_row_groups_state::kStateKey);
  refuse_remote_reads(inputs.remote_paths, scopes);
  if (!inputs.byte_ranges.empty()) {
    client.registered_state->Insert(
      sirius::planner::scan_byte_ranges_state::kStateKey,
      duckdb::make_shared_ptr<sirius::planner::scan_byte_ranges_state>(inputs.byte_ranges));
  }
  if (!row_groups.empty()) {
    client.registered_state->Insert(
      sirius::planner::scan_row_groups_state::kStateKey,
      duckdb::make_shared_ptr<sirius::planner::scan_row_groups_state>(row_groups));
  }
}

// Names and types of a bound plan's output, for a RESULT_COLLECTOR terminal.
duckdb::shared_ptr<duckdb::PreparedStatementData> make_prepared(
  const duckdb::vector<duckdb::Identifier>& names, const duckdb::vector<duckdb::LogicalType>& types)
{
  auto prepared =
    duckdb::make_shared_ptr<duckdb::PreparedStatementData>(duckdb::StatementType::SELECT_STATEMENT);
  prepared->names = names;
  prepared->types = types;
  return prepared;
}

// Bind and optimize serialized Substrait `Plan` bytes to a DuckDB LogicalOperator.
sirius::exec::bound_plan bind_substrait(duckdb::Connection& conn, const std::string& substrait_plan)
{
  auto& client = *conn.context;
  duckdb::SubstraitToDuckDB transformer(conn.context, substrait_plan, /*json=*/false);
  auto relation = transformer.TransformPlan();

  duckdb::Planner planner(client);
  planner.CreatePlan(duckdb::make_uniq<duckdb::RelationStatement>(relation));

  auto prepared       = make_prepared(planner.names, planner.types);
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

// Lower a Substrait plan (serialized bytes, or protobuf JSON when `json`) to a bound+optimized
// DuckDB LogicalOperator. `scopes` is the set of object-store snapshots the execution captured
// when its binding began (empty = none).
sirius::exec::bound_plan lower_substrait(duckdb::Connection& conn,
                                         const std::string& plan_text,
                                         const ObjectStoreScopeSet& scopes,
                                         bool json,
                                         const row_group_selections& row_groups = {})
{
  auto const substrait_plan = serialized_plan_of(plan_text, json);
  // The same parse lists the plan's byte ranges and its remote reads.
  install_scan_inputs(
    *conn.context, sirius::planner::inspect_scan_plan_inputs(substrait_plan), row_groups, scopes);
  return bind_substrait(conn, substrait_plan);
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

// ---------------------------------------------------------------------------
// Embedder host allocator
// ---------------------------------------------------------------------------

// Thrown when the embedder's HostAllocator returns null. Derives from rmm::out_of_memory so
// cucascade's allocation paths treat it as any other exhaustion; classify_current_exception()
// recognizes it first and reports host (not device) memory.
struct host_allocator_out_of_memory : rmm::out_of_memory {
  explicit host_allocator_out_of_memory(const std::string& what) : rmm::out_of_memory(what.c_str())
  {
  }
};

constexpr const char* kHostAllocatorToken = "sirius host allocator";

// The embedder's callbacks plus their accounting. Shared by everything that can allocate
// through them (host pools, the embedded DuckDB, exported Arrow buffers), so it outlives the
// Context for as long as an exported array does.
struct host_allocator_state {
  HostAllocator callbacks;
  bool pin_pools{true};
  std::atomic<std::uint64_t> outstanding_allocations{0};
  std::atomic<std::uint64_t> outstanding_bytes{0};
  std::atomic<std::uint64_t> peak_bytes{0};
  std::atomic<std::uint64_t> total_allocations{0};
  std::atomic<std::uint64_t> failed_allocations{0};
  std::atomic<std::uint64_t> unpinned_pools{0};
  std::atomic<std::uint64_t> export_bytes{0};

  // nullptr on exhaustion; never throws.
  void* allocate(std::size_t bytes, std::size_t alignment) noexcept
  {
    void* const pointer = callbacks.allocate(callbacks.ctx, bytes, alignment);
    if (pointer == nullptr) {
      failed_allocations.fetch_add(1, std::memory_order_relaxed);
      return nullptr;
    }
    total_allocations.fetch_add(1, std::memory_order_relaxed);
    outstanding_allocations.fetch_add(1, std::memory_order_relaxed);
    auto const now  = outstanding_bytes.fetch_add(bytes, std::memory_order_relaxed) + bytes;
    auto const peak = peak_bytes.load(std::memory_order_relaxed);
    if (now > peak) {
      auto expected = peak;
      while (now > expected && !peak_bytes.compare_exchange_weak(expected, now)) {}
    }
    return pointer;
  }

  void deallocate(void* pointer, std::size_t bytes, std::size_t alignment) noexcept
  {
    if (pointer == nullptr) { return; }
    callbacks.deallocate(callbacks.ctx, pointer, alignment);
    outstanding_allocations.fetch_sub(1, std::memory_order_relaxed);
    outstanding_bytes.fetch_sub(bytes, std::memory_order_relaxed);
  }

  [[noreturn]] static void throw_out_of_memory(std::size_t bytes, const char* what)
  {
    throw host_allocator_out_of_memory(std::string(kHostAllocatorToken) + ": allocate(" +
                                       std::to_string(bytes) + " bytes) returned null for " + what);
  }
};

std::size_t host_page_size()
{
  static const std::size_t size = [] {
    long const reported = ::sysconf(_SC_PAGESIZE);
    return reported > 0 ? static_cast<std::size_t>(reported) : std::size_t{4096};
  }();
  return size;
}

// Upstream of cucascade's fixed-size host pools: each pool (and each pool growth) is one
// page-aligned allocation from the embedder, registered with CUDA so it is page-locked like the
// pools Sirius allocates itself. Copyable (cuda::mr::any_resource stores a copy); every copy
// shares the state, and the set of registered pointers lives in the state.
class host_allocator_upstream {
 public:
  explicit host_allocator_upstream(std::shared_ptr<host_allocator_state> state)
    : _state(std::move(state)), _registered(std::make_shared<registered_set>())
  {
  }

  void* allocate(::cuda::stream_ref, std::size_t bytes, std::size_t = alignof(std::max_align_t))
  {
    if (bytes == 0) { return nullptr; }
    void* const pointer = _state->allocate(bytes, host_page_size());
    if (pointer == nullptr) { host_allocator_state::throw_out_of_memory(bytes, "a host pool"); }
    if (_state->pin_pools) {
      auto const status =
        cudaHostRegister(pointer, bytes, cudaHostRegisterPortable | cudaHostRegisterMapped);
      if (status == cudaSuccess) {
        std::lock_guard lock(_registered->mutex);
        _registered->pointers.insert(pointer);
      } else {
        (void)cudaGetLastError();
        _state->unpinned_pools.fetch_add(1, std::memory_order_relaxed);
        SIRIUS_LOG_WARN(
          "[sirius_ffi] cudaHostRegister of a {}-byte host pool failed ({}); the "
          "pool is used unpinned",
          bytes,
          cudaGetErrorName(status));
      }
    } else {
      _state->unpinned_pools.fetch_add(1, std::memory_order_relaxed);
    }
    return pointer;
  }

  void deallocate(::cuda::stream_ref,
                  void* pointer,
                  std::size_t bytes,
                  std::size_t = alignof(std::max_align_t)) noexcept
  {
    if (pointer == nullptr) { return; }
    bool registered = false;
    {
      std::lock_guard lock(_registered->mutex);
      registered = _registered->pointers.erase(pointer) != 0;
    }
    if (registered && cudaHostUnregister(pointer) != cudaSuccess) { (void)cudaGetLastError(); }
    _state->deallocate(pointer, bytes, host_page_size());
  }

  void* allocate_sync(std::size_t bytes, std::size_t alignment = alignof(std::max_align_t))
  { return allocate(::cuda::stream_ref{cudaStream_t{nullptr}}, bytes, alignment); }

  void deallocate_sync(void* pointer,
                       std::size_t bytes,
                       std::size_t alignment = alignof(std::max_align_t)) noexcept
  { deallocate(::cuda::stream_ref{cudaStream_t{nullptr}}, pointer, bytes, alignment); }

  [[nodiscard]] bool operator==(host_allocator_upstream const& other) const noexcept
  { return _state == other._state; }

  friend void get_property(host_allocator_upstream const&, ::cuda::mr::device_accessible) noexcept
  {
  }
  friend void get_property(host_allocator_upstream const&, ::cuda::mr::host_accessible) noexcept {}

 private:
  struct registered_set {
    std::mutex mutex;
    std::set<void*> pointers;
  };
  std::shared_ptr<host_allocator_state> _state;
  std::shared_ptr<registered_set> _registered;
};

// DuckDB instance allocator over the embedder's callbacks. DuckDB passes sizes on free, and has
// no alignment parameter; 16 covers every type it stores.
constexpr std::size_t kDuckDbAlignment = 16;

struct duckdb_allocator_data : duckdb::PrivateAllocatorData {
  explicit duckdb_allocator_data(std::shared_ptr<host_allocator_state> state_p)
    : state(std::move(state_p))
  {
  }
  std::shared_ptr<host_allocator_state> state;
};

duckdb::data_ptr_t duckdb_allocate(duckdb::PrivateAllocatorData* data, duckdb::idx_t size)
{
  // A null return becomes DuckDB's OutOfMemoryException in Allocator::AllocateData.
  auto& state = *static_cast<duckdb_allocator_data*>(data)->state;
  return static_cast<duckdb::data_ptr_t>(state.allocate(size, kDuckDbAlignment));
}

void duckdb_free(duckdb::PrivateAllocatorData* data, duckdb::data_ptr_t pointer, duckdb::idx_t size)
{ static_cast<duckdb_allocator_data*>(data)->state->deallocate(pointer, size, kDuckDbAlignment); }

duckdb::data_ptr_t duckdb_reallocate(duckdb::PrivateAllocatorData* data,
                                     duckdb::data_ptr_t pointer,
                                     duckdb::idx_t old_size,
                                     duckdb::idx_t size)
{
  auto& state        = *static_cast<duckdb_allocator_data*>(data)->state;
  auto* const larger = static_cast<duckdb::data_ptr_t>(state.allocate(size, kDuckDbAlignment));
  if (larger == nullptr) { return nullptr; }  // the old block stays valid; DuckDB throws
  std::memcpy(larger, pointer, std::min(old_size, size));
  state.deallocate(pointer, old_size, kDuckDbAlignment);
  return larger;
}

// ---------------------------------------------------------------------------
// Host Arrow export through the embedder allocator
// ---------------------------------------------------------------------------

constexpr std::size_t kArrowAlignment = 64;

// Owner of one deep-copied ArrowArray node: its buffers (from the embedder allocator), its
// children and their pointer table.
struct exported_array {
  struct buffer {
    void* pointer{nullptr};
    std::size_t bytes{0};
  };
  std::shared_ptr<host_allocator_state> state;
  std::vector<buffer> owned;
  std::vector<const void*> buffer_table;
  std::vector<ArrowArray> children;
  std::vector<ArrowArray*> child_table;

  ~exported_array()
  {
    for (auto& child : children) {
      if (child.release != nullptr) { child.release(&child); }
    }
    for (auto const& b : owned) {
      state->deallocate(b.pointer, b.bytes, kArrowAlignment);
      state->export_bytes.fetch_sub(b.bytes, std::memory_order_relaxed);
    }
  }
};

void release_exported_array(ArrowArray* array) noexcept
{
  if (array == nullptr || array->release == nullptr) { return; }
  delete static_cast<exported_array*>(array->private_data);
  array->release      = nullptr;
  array->private_data = nullptr;
}

// Byte width of a fixed-width Arrow format, 0 when `format` is not fixed-width.
std::size_t arrow_fixed_width(std::string_view format)
{
  if (format.size() == 1) {
    switch (format[0]) {
      case 'c':
      case 'C': return 1;
      case 's':
      case 'S':
      case 'e': return 2;
      case 'i':
      case 'I':
      case 'f': return 4;
      case 'l':
      case 'L':
      case 'g': return 8;
      default: return 0;
    }
  }
  if (format == "tdD" || format == "tts" || format == "ttm" || format == "tiM") { return 4; }
  if (format == "tdm" || format == "ttu" || format == "ttn" || format == "tiD") { return 8; }
  if (format == "tin") { return 16; }
  if (format.rfind("ts", 0) == 0 || format.rfind("tD", 0) == 0) { return 8; }
  if (format.rfind("d:", 0) == 0) {
    int precision = 0, scale = 0, bits = 128;
    if (std::sscanf(std::string(format).c_str(), "d:%d,%d,%d", &precision, &scale, &bits) >= 2 &&
        bits % 8 == 0) {
      return static_cast<std::size_t>(bits / 8);
    }
    return 0;
  }
  if (format.rfind("w:", 0) == 0) {
    return static_cast<std::size_t>(
      std::strtoul(std::string(format.substr(2)).c_str(), nullptr, 10));
  }
  return 0;
}

// Deep-copies `source` (described by `schema`) into buffers from the embedder allocator.
// Returns false, leaving `out` untouched, for a layout this copier does not know (dictionary,
// union, run-end, string-view, ...): the caller then exports DuckDB's own buffers.
// @throws host_allocator_out_of_memory when the allocator returns null.
bool copy_arrow_array(const std::shared_ptr<host_allocator_state>& state,
                      const ArrowSchema& schema,
                      const ArrowArray& source,
                      ArrowArray& out)
{
  if (source.dictionary != nullptr || schema.dictionary != nullptr) { return false; }
  std::string_view const format = schema.format == nullptr ? "" : schema.format;
  auto const rows               = static_cast<std::size_t>(source.offset + source.length);

  // Byte size of each buffer slot, by layout.
  std::vector<std::size_t> sizes;
  std::size_t const validity = (rows + 7) / 8;
  if (format == "n") {
    // no buffers
  } else if (format == "b") {
    sizes = {validity, validity};
  } else if (auto const width = arrow_fixed_width(format); width != 0) {
    sizes = {validity, width * rows};
  } else if (format == "u" || format == "z") {
    if (source.n_buffers < 3) { return false; }
    auto const* offsets = static_cast<const std::int32_t*>(source.buffers[1]);
    sizes               = {
      validity, 4 * (rows + 1), offsets == nullptr ? 0 : static_cast<std::size_t>(offsets[rows])};
  } else if (format == "U" || format == "Z") {
    if (source.n_buffers < 3) { return false; }
    auto const* offsets = static_cast<const std::int64_t*>(source.buffers[1]);
    sizes               = {
      validity, 8 * (rows + 1), offsets == nullptr ? 0 : static_cast<std::size_t>(offsets[rows])};
  } else if (format == "+s" || format.rfind("+w:", 0) == 0) {
    sizes = {validity};
  } else if (format == "+l" || format == "+m") {
    sizes = {validity, 4 * (rows + 1)};
  } else if (format == "+L") {
    sizes = {validity, 8 * (rows + 1)};
  } else {
    return false;
  }
  if (static_cast<std::size_t>(source.n_buffers) != sizes.size() ||
      source.n_children != schema.n_children) {
    return false;
  }

  auto owner   = std::make_unique<exported_array>();
  owner->state = state;
  owner->children.resize(static_cast<std::size_t>(source.n_children));
  for (std::int64_t i = 0; i < source.n_children; ++i) {
    if (!copy_arrow_array(state, *schema.children[i], *source.children[i], owner->children[i])) {
      return false;  // ~exported_array releases the children copied so far
    }
  }
  for (auto& child : owner->children) {
    owner->child_table.push_back(&child);
  }
  owner->buffer_table.assign(sizes.size(), nullptr);
  owner->owned.reserve(sizes.size());
  for (std::size_t i = 0; i < sizes.size(); ++i) {
    if (source.buffers[i] == nullptr) { continue; }  // an absent validity bitmap stays absent
    // A present buffer stays present even when empty (zero-row strings keep their offsets).
    auto const bytes       = std::max<std::size_t>(sizes[i], 1);
    void* const allocation = state->allocate(bytes, kArrowAlignment);
    if (allocation == nullptr) {
      host_allocator_state::throw_out_of_memory(bytes, "an Arrow result buffer");
    }
    state->export_bytes.fetch_add(bytes, std::memory_order_relaxed);
    owner->owned.push_back({allocation, bytes});
    std::memcpy(allocation, source.buffers[i], sizes[i]);
    owner->buffer_table[i] = allocation;
  }

  out              = {};
  out.length       = source.length;
  out.null_count   = source.null_count;
  out.offset       = source.offset;
  out.n_buffers    = source.n_buffers;
  out.n_children   = source.n_children;
  out.buffers      = owner->buffer_table.empty() ? nullptr : owner->buffer_table.data();
  out.children     = owner->child_table.empty() ? nullptr : owner->child_table.data();
  out.dictionary   = nullptr;
  out.release      = release_exported_array;
  out.private_data = owner.release();
  return true;
}

// An ArrowArrayStream that re-homes every batch of `inner` into the embedder allocator.
struct rehoming_stream {
  ArrowArrayStream inner{};
  owned_arrow<ArrowSchema> schema;
  std::shared_ptr<host_allocator_state> state;
  std::string error;

  ~rehoming_stream()
  {
    if (inner.release != nullptr) { inner.release(&inner); }
  }

  static rehoming_stream* of(ArrowArrayStream* stream)
  { return static_cast<rehoming_stream*>(stream->private_data); }

  static int get_schema(ArrowArrayStream* stream, ArrowSchema* out) noexcept
  {
    auto* self = of(stream);
    return self->inner.get_schema(&self->inner, out);
  }

  static int get_next(ArrowArrayStream* stream, ArrowArray* out) noexcept
  {
    auto* self = of(stream);
    self->error.clear();
    ArrowArray batch{};
    if (int const rc = self->inner.get_next(&self->inner, &batch); rc != 0) { return rc; }
    if (batch.release == nullptr) {
      *out = batch;
      return 0;
    }
    try {
      ArrowArray copy{};
      if (copy_arrow_array(self->state, self->schema.value, batch, copy)) {
        batch.release(&batch);
        *out = copy;
      } else {
        *out = batch;  // a layout the copier does not know keeps DuckDB's buffers
      }
      return 0;
    } catch (const std::exception& e) {
      batch.release(&batch);
      self->error  = e.what();
      out->release = nullptr;
      return ENOMEM;
    }
  }

  static const char* get_last_error(ArrowArrayStream* stream) noexcept
  {
    auto* self = of(stream);
    if (!self->error.empty()) { return self->error.c_str(); }
    return self->inner.get_last_error != nullptr ? self->inner.get_last_error(&self->inner)
                                                 : nullptr;
  }

  static void release(ArrowArrayStream* stream) noexcept
  {
    if (stream == nullptr || stream->release == nullptr) { return; }
    delete of(stream);
    stream->release      = nullptr;
    stream->private_data = nullptr;
  }
};

// Export `result` to `out`; with an embedder allocator the batches' buffers come from it.
void export_result_stream(duckdb::unique_ptr<duckdb::QueryResult> result,
                          ArrowArrayStream& out,
                          const std::shared_ptr<host_allocator_state>& state)
{
  if (!state) {
    sirius::exec::export_arrow_result(std::move(result), out, kArrowBatchSize);
    return;
  }
  auto wrapper   = std::make_unique<rehoming_stream>();
  wrapper->state = state;
  sirius::exec::export_arrow_result(std::move(result), wrapper->inner, kArrowBatchSize);
  if (wrapper->inner.get_schema(&wrapper->inner, &wrapper->schema.value) != 0) {
    auto const* message = wrapper->inner.get_last_error(&wrapper->inner);
    throw std::runtime_error(std::string("result export: get_schema failed: ") +
                             (message != nullptr ? message : "no error message"));
  }
  out = {rehoming_stream::get_schema,
         rehoming_stream::get_next,
         rehoming_stream::get_last_error,
         rehoming_stream::release,
         wrapper.release()};
}

// Handles the embedder still holds; shared so a late release never touches a dead Context.
struct live_counters {
  std::atomic<std::uint64_t> fragments{0};
  std::atomic<std::uint64_t> device_batches{0};
};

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

  // The embedder's host allocator; null when the Context uses Sirius's own allocators. Set
  // before bring_up() and never changed.
  std::shared_ptr<host_allocator_state> host_allocator;
  // Fragments and device batches the embedder still holds.
  std::shared_ptr<live_counters> live = std::make_shared<live_counters>();
  // Host-pool bytes in use when bring_up() finished: the engine's standing host structures.
  std::uint64_t host_baseline_bytes{0};
  // One resource ref per active GPU, at a stable address (Context::device_resource_addr).
  // Filled by bring_up() and read-only afterwards.
  std::map<int, rmm::device_async_resource_ref> device_resources;

  cucascade::memory::memory_space& gpu_space(int gpu_id) const
  {
    auto* const space =
      context->get_memory_manager().get_memory_space(cucascade::memory::Tier::GPU, gpu_id);
    auto const& active = context->active_gpu_ids();
    if (space == nullptr || std::find(active.begin(), active.end(), gpu_id) == active.end()) {
      throw std::invalid_argument("GPU " + std::to_string(gpu_id) +
                                  " is not an active GPU of this Context");
    }
    return *space;
  }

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
    if (host_allocator) {
      context->set_host_upstream_factory(
        [state = host_allocator](
          int, std::size_t) -> ::cuda::mr::any_resource<::cuda::mr::device_accessible> {
          return {host_allocator_upstream(state)};
        });
    }
    context->initialize(config);
    for (int const gpu_id : context->active_gpu_ids()) {
      device_resources.emplace(gpu_id, gpu_space(gpu_id).get_default_allocator());
    }

    // Substrait lowering uses core functions and resolves local_files reads to parquet_scan.
    if (host_allocator) {
      // The private DuckDB instance allocates through the embedder too: bind and optimizer
      // scratch, and the materialized result a result fragment holds until it is exported.
      duckdb::DBConfig db_config;
      db_config.allocator = duckdb::make_uniq<duckdb::Allocator>(
        duckdb_allocate,
        duckdb_free,
        duckdb_reallocate,
        duckdb::make_uniq<duckdb_allocator_data>(host_allocator));
      db = duckdb::make_uniq<duckdb::DuckDB>(nullptr, &db_config);
    } else {
      db = duckdb::make_uniq<duckdb::DuckDB>(nullptr);
    }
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

    for (auto const* space :
         context->get_memory_manager().get_memory_spaces_for_tier(cucascade::memory::Tier::HOST)) {
      auto* resource =
        space != nullptr
          ? space->get_memory_resource_as<cucascade::memory::fixed_size_host_memory_resource>()
          : nullptr;
      if (resource != nullptr) { host_baseline_bytes += resource->get_total_allocated_bytes(); }
    }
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

  export_result_stream(
    std::move(result), *reinterpret_cast<ArrowArrayStream*>(out_stream_addr), host_allocator);
}

// ---------------------------------------------------------------------------
// Memory, caches, cancellation
// ---------------------------------------------------------------------------

MemoryStats Context::device_memory_stats(int gpu_id) const
{
  auto& space = impl_->gpu_space(gpu_id);
  MemoryStats stats;
  stats.limit_bytes    = space.get_max_memory();
  stats.reserved_bytes = space.get_total_reserved_memory();
  if (auto* resource =
        space.get_memory_resource_as<cucascade::memory::reservation_aware_resource_adaptor>()) {
    stats.current_bytes = resource->get_total_allocated_bytes();
    stats.peak_bytes    = resource->get_peak_total_allocated_bytes();
  }
  return stats;
}

MemoryStats Context::host_memory_stats() const
{
  MemoryStats stats;
  for (auto const* space : impl_->context->get_memory_manager().get_memory_spaces_for_tier(
         cucascade::memory::Tier::HOST)) {
    if (space == nullptr) { continue; }
    stats.limit_bytes += space->get_max_memory();
    stats.reserved_bytes += space->get_total_reserved_memory();
    if (auto* resource =
          space->get_memory_resource_as<cucascade::memory::fixed_size_host_memory_resource>()) {
      stats.current_bytes += resource->get_total_allocated_bytes();
      // Per-space peaks need not coincide; their sum bounds the true peak from above.
      stats.peak_bytes += resource->get_peak_total_allocated_bytes();
    }
  }
  return stats;
}

HostAllocatorStats Context::host_allocator_stats() const
{
  HostAllocatorStats stats;
  if (auto const& state = impl_->host_allocator) {
    stats.outstanding_allocations = state->outstanding_allocations.load();
    stats.outstanding_bytes       = state->outstanding_bytes.load();
    stats.peak_bytes              = state->peak_bytes.load();
    stats.total_allocations       = state->total_allocations.load();
    stats.failed_allocations      = state->failed_allocations.load();
    stats.unpinned_pools          = state->unpinned_pools.load();
  }
  return stats;
}

std::uintptr_t Context::device_resource_addr(int gpu_id) const
{
  auto const it = impl_->device_resources.find(gpu_id);
  if (it == impl_->device_resources.end()) {
    throw std::invalid_argument("GPU " + std::to_string(gpu_id) +
                                " is not an active GPU of this Context");
  }
  return reinterpret_cast<std::uintptr_t>(&it->second);
}

void Context::clear_caches()
{
  // conn_mutex keeps builds and runs of this Context out; the slot keeps every execution
  // window out, as the reset_sirius_cache table function does.
  std::lock_guard<std::mutex> lock(impl_->conn_mutex);
  duckdb::SiriusContext::SlotGuard slot(
    *impl_->context, *impl_->conn->context, sirius::exec::query_admission::access::maintenance);
  impl_->context->get_scan_manager().reset_caches();
}

std::uint64_t Context::trim_device_pools()
{
  std::uint64_t released = 0;
  for (int const gpu_id : impl_->context->active_gpu_ids()) {
    auto* resource =
      impl_->gpu_space(gpu_id)
        .get_memory_resource_as<cucascade::memory::reservation_aware_resource_adaptor>();
    auto const pool = resource != nullptr ? resource->pool_handle() : nullptr;
    if (pool == nullptr) {
      continue;
    }  // an upstream without a CUDA memory pool has nothing to trim
    rmm::cuda_set_device_raii const device_guard{rmm::cuda_device_id{gpu_id}};
    std::uint64_t before = 0, after = 0;
    auto reserved = [&](std::uint64_t& out) {
      return cudaMemPoolGetAttribute(pool, cudaMemPoolAttrReservedMemCurrent, &out) == cudaSuccess;
    };
    bool const measured = reserved(before);
    if (auto const status = cudaMemPoolTrimTo(pool, 0); status != cudaSuccess) {
      (void)cudaGetLastError();
      throw cudf::cuda_error(std::string("cudaMemPoolTrimTo failed on GPU ") +
                               std::to_string(gpu_id) + ": " + cudaGetErrorName(status),
                             status);
    }
    if (measured && reserved(after) && before > after) { released += before - after; }
    if (!measured) { (void)cudaGetLastError(); }
  }
  return released;
}

LeakReport Context::leak_report() const
{
  LeakReport report;
  std::string text;
  for (int const gpu_id : impl_->context->active_gpu_ids()) {
    auto const stats = device_memory_stats(gpu_id);
    report.device_bytes += stats.current_bytes;
    text += "gpu " + std::to_string(gpu_id) + ": allocated=" + std::to_string(stats.current_bytes) +
            " peak=" + std::to_string(stats.peak_bytes) +
            " reserved=" + std::to_string(stats.reserved_bytes) +
            " limit=" + std::to_string(stats.limit_bytes) + "\n";
  }
  auto const host            = host_memory_stats();
  report.host_bytes          = host.current_bytes;
  report.host_baseline_bytes = impl_->host_baseline_bytes;
  text += "host pools: allocated=" + std::to_string(host.current_bytes) +
          " baseline=" + std::to_string(impl_->host_baseline_bytes) +
          " peak=" + std::to_string(host.peak_bytes) +
          " reserved=" + std::to_string(host.reserved_bytes) +
          " limit=" + std::to_string(host.limit_bytes) + "\n";
  report.live_fragments      = impl_->live->fragments.load();
  report.live_device_batches = impl_->live->device_batches.load();
  if (auto const& state = impl_->host_allocator) {
    report.live_export_bytes = state->export_bytes.load();
    text += "host allocator: outstanding_allocations=" +
            std::to_string(state->outstanding_allocations.load()) +
            " outstanding_bytes=" + std::to_string(state->outstanding_bytes.load()) +
            " (pools and the embedded DuckDB stay allocated while the Context lives)\n";
  }
  text += "live fragments=" + std::to_string(report.live_fragments) +
          " live device batches=" + std::to_string(report.live_device_batches) +
          " live export bytes=" + std::to_string(report.live_export_bytes) + "\n";
  report.text = std::move(text);
  return report;
}

void Context::cancel() noexcept
{
  try {
    impl_->conn->Interrupt();
  } catch (...) {  // NOLINT(bugprone-empty-catch)
  }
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

std::unique_ptr<Context> make_context_with_options(const ContextOptions& options)
{
  auto const& allocator = options.host_allocator;
  if ((allocator.allocate == nullptr) != (allocator.deallocate == nullptr)) {
    throw std::invalid_argument(
      "ContextOptions.host_allocator: allocate and deallocate must be set together");
  }
  if (!options.gpu_ids.empty()) { validate_gpu_ids(options.gpu_ids); }
  auto config = !options.gpu_ids.empty()
                  ? config_with_gpus(options.config_path, options.gpu_ids)
                  : (options.config_path.empty()
                       ? sirius::parsed_sirius_config{}
                       : sirius::parsed_sirius_config::from_file(options.config_path));
  auto impl   = std::make_unique<Context::Impl>();
  if (allocator.is_set()) {
    impl->host_allocator            = std::make_shared<host_allocator_state>();
    impl->host_allocator->callbacks = allocator;
    impl->host_allocator->pin_pools = options.pin_host_pools;
  }
  impl->bring_up(config);
  return std::unique_ptr<Context>(new Context(std::move(impl)));
}

std::unique_ptr<std::vector<int>> Context::active_gpu_ids() const
{
  return std::make_unique<std::vector<int>>(impl_->context->active_gpu_ids());
}

// ---------------------------------------------------------------------------
// Fragment
// ---------------------------------------------------------------------------

namespace {

// Block until everything enqueued on `stream` has finished.
void synchronize_stream(::cuda::stream_ref stream)
{
  if (auto const status = cudaStreamSynchronize(stream.get()); status != cudaSuccess) {
    (void)cudaGetLastError();
    throw cudf::cuda_error(std::string("cudaStreamSynchronize failed: ") + cudaGetErrorName(status),
                           status);
  }
}

}  // namespace

// One GPU-resident table shared between a DeviceBatch handle and the Arrow device arrays
// exported from it.
struct device_batch_state {
  device_batch_state(std::shared_ptr<live_counters> live_p,
                     std::shared_ptr<cucascade::data_batch> batch_p)
    : live(std::move(live_p)), batch(std::move(batch_p))
  { live->device_batches.fetch_add(1); }
  ~device_batch_state() { live->device_batches.fetch_sub(1); }

  device_batch_state(const device_batch_state&)            = delete;
  device_batch_state& operator=(const device_batch_state&) = delete;

  std::shared_ptr<live_counters> live;
  std::shared_ptr<cucascade::data_batch> batch;
  // Borrowed from `batch`, which nothing else can reach while this state owns it.
  cudf::table_view view;
  int gpu_id{0};
  std::size_t bytes{0};
};

struct DeviceBatch::Impl {
  Context::Impl* ctx{nullptr};
  // Null once the batch was consumed by Fragment::push_device.
  std::shared_ptr<device_batch_state> state;

  device_batch_state& require(const char* what) const
  {
    if (!state) {
      throw std::logic_error(std::string("DeviceBatch: ") + what +
                             " on a batch that was consumed by push_device()");
    }
    return *state;
  }

  static std::shared_ptr<device_batch_state> make_state(
    Context::Impl& ctx, std::shared_ptr<cucascade::data_batch> batch);
};

// Wrap `batch` (just pulled from an output, or just built) as device-batch state: bring it
// back to the GPU if the engine spilled it, wait for its writer, and take a view.
std::shared_ptr<device_batch_state> DeviceBatch::Impl::make_state(
  Context::Impl& ctx, std::shared_ptr<cucascade::data_batch> batch)
{
  bool const on_gpu = batch->to_read_only().get_current_tier() == cucascade::memory::Tier::GPU;
  if (!on_gpu) {
    auto const& gpus = ctx.context->active_gpu_ids();
    if (gpus.empty()) { throw std::runtime_error("DeviceBatch: the engine has no active GPU"); }
    auto& space = ctx.gpu_space(gpus.front());
    rmm::cuda_set_device_raii const device_guard{rmm::cuda_device_id{space.get_device_id()}};
    auto const stream  = cudf::get_default_stream();
    auto mutable_batch = batch->to_mutable();
    mutable_batch.convert_to<cucascade::gpu_table_representation>(
      sirius::converter_registry::get(), &space, stream);
  }
  auto state      = std::make_shared<device_batch_state>(ctx.live, std::move(batch));
  auto read_only  = state->batch->to_read_only();
  auto const* gpu = dynamic_cast<const cucascade::gpu_table_representation*>(read_only.get_data());
  if (gpu == nullptr) { throw std::runtime_error("DeviceBatch: the batch is not a GPU table"); }
  state->gpu_id = gpu->get_device_id();
  rmm::cuda_set_device_raii const device_guard{rmm::cuda_device_id{state->gpu_id}};
  auto const stream = cudf::get_default_stream();
  gpu->wait_for_writer(stream);
  synchronize_stream(stream);
  state->view  = gpu->get_table_view();
  state->bytes = gpu->get_size_in_bytes();
  return state;
}

namespace {

// Device bytes a column view spans (validity, data, string chars, children), for accounting an
// imported batch whose buffers the engine did not allocate.
std::size_t column_view_bytes(cudf::column_view const& column, ::cuda::stream_ref stream)
{
  std::size_t bytes = column.nullable() ? cudf::bitmask_allocation_size_bytes(column.size()) : 0;
  if (column.type().id() == cudf::type_id::STRING) {
    cudf::strings_column_view const strings(column);
    if (column.size() > 0) {
      bytes += static_cast<std::size_t>(strings.chars_size(stream));
      bytes += column_view_bytes(strings.offsets(), stream);
    }
    return bytes;
  }
  if (cudf::is_fixed_width(column.type())) {
    bytes += static_cast<std::size_t>(column.size()) * cudf::size_of(column.type());
  }
  for (auto child = column.child_begin(); child != column.child_end(); ++child) {
    bytes += column_view_bytes(*child, stream);
  }
  return bytes;
}

cudf::column_metadata metadata_of(cudf::column_view const& column, std::string name)
{
  cudf::column_metadata metadata{std::move(name)};
  for (auto child = column.child_begin(); child != column.child_end(); ++child) {
    metadata.children_meta.push_back(metadata_of(*child, {}));
  }
  return metadata;
}

// An ArrowDeviceArray taken over from the embedder, with the cuDF view over it. Released when
// the engine drops the batch built on it.
struct imported_device_array {
  ArrowDeviceArray array{};
  cudf::unique_table_view_t view{
    nullptr, cudf::custom_view_deleter<cudf::table_view>{cudf::owned_columns_t{}}};

  imported_device_array() = default;
  ~imported_device_array()
  {
    view.reset();
    if (array.array.release != nullptr) { array.array.release(&array.array); }
  }
  imported_device_array(const imported_device_array&)            = delete;
  imported_device_array& operator=(const imported_device_array&) = delete;
};

// Private data of an ArrowDeviceArray exported from a DeviceBatch: cuDF's (non-owning) export
// plus a share of the batch it points into.
struct exported_device_array {
  cudf::unique_device_array_t inner{nullptr, [](ArrowDeviceArray*) {}};
  std::shared_ptr<device_batch_state> state;
};

void release_exported_device_array(ArrowArray* array) noexcept
{
  if (array == nullptr || array->release == nullptr) { return; }
  // Destroys cuDF's array (releasing its children and any converted buffers) and then drops
  // the share of the batch.
  delete static_cast<exported_device_array*>(array->private_data);
  array->release      = nullptr;
  array->private_data = nullptr;
}

}  // namespace

// PIMPL around one streaming_fragment.
struct Fragment::Impl {
  // `counted` is false for a PreparedFragment's declaration template, which is never built.
  explicit Impl(Context::Impl& ctx, bool counted = true)
    : ctx(ctx), live(counted ? ctx.live : nullptr)
  {
    if (live) { live->fragments.fetch_add(1); }
  }
  ~Impl()
  {
    // The plan and its queues go before the count drops, so a leak report that sees zero
    // fragments also sees their memory released.
    fragment.reset();
    if (live) { live->fragments.fetch_sub(1); }
  }

  Context::Impl& ctx;
  std::shared_ptr<live_counters> live;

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
  // Fragment::declare_parquet_row_groups, keyed by the path as declared.
  row_group_selections row_groups;

  // Copy the declarations of `other` (a PreparedFragment's template) into this unbuilt fragment.
  void copy_declarations(const Impl& other)
  {
    inputs            = other.inputs;
    outputs           = other.outputs;
    broadcast_outputs = other.broadcast_outputs;
    hash_key_columns  = other.hash_key_columns;
    row_groups        = other.row_groups;
  }

  // Produces the bound plan of a build, given the object-store scopes captured for it. Runs
  // inside the build's transaction, after the input streams are declared and their views exist.
  using plan_binder = std::function<sirius::exec::bound_plan(const ObjectStoreScopeSet&)>;

  // Shared body of build()/build_json() and PreparedFragment::new_run().
  void build_with(const plan_binder& bind);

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

void Fragment::declare_parquet_row_groups(const std::string& path,
                                          const std::vector<std::int32_t>& row_groups)
{
  impl_->require_not_built("declare_parquet_row_groups");
  if (path.empty()) {
    throw std::invalid_argument("declare_parquet_row_groups: the path must not be empty");
  }
  for (auto const row_group : row_groups) {
    if (row_group < 0) {
      throw std::invalid_argument("declare_parquet_row_groups: negative row-group ordinal " +
                                  std::to_string(row_group));
    }
  }
  impl_->row_groups[path] = row_groups;
}

void Fragment::build(const std::string& substrait_plan) { impl_->build(substrait_plan, false); }

void Fragment::build_json(const std::string& json_plan) { impl_->build(json_plan, true); }

void Fragment::Impl::build(const std::string& substrait_plan, bool json)
{
  require_not_built("build");
  build_with([&](const ObjectStoreScopeSet& scopes) {
    return lower_substrait(*ctx.conn, substrait_plan, scopes, json, row_groups);
  });
}

void Fragment::Impl::build_with(const plan_binder& bind)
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
    spec.plan_source = [this, &bind, captured](duckdb::ClientContext&) {
      create_stream_views();
      return bind(*captured);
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
    try {
      built->build();
    } catch (...) {
      // Per-plan scan inputs never outlive their plan's generation, failed or not.
      ctx.conn->context->registered_state->Remove(
        sirius::planner::scan_row_groups_state::kStateKey);
      throw;
    }
    ctx.conn->context->registered_state->Remove(sirius::planner::scan_row_groups_state::kStateKey);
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
  export_result_stream(std::move(result),
                       *reinterpret_cast<ArrowArrayStream*>(out_stream_addr),
                       impl_->ctx.host_allocator);
}

// ---------------------------------------------------------------------------
// Device-side inputs and results
// ---------------------------------------------------------------------------

std::unique_ptr<DeviceBatch> Fragment::pull_device(std::uint64_t stream_id)
{
  impl_->require_built("pull_device()");
  auto batch = impl_->fragment->pull(stream_id);
  if (!batch.has_value() || *batch == nullptr) { return nullptr; }
  auto handle   = std::make_unique<DeviceBatch::Impl>();
  handle->ctx   = &impl_->ctx;
  handle->state = DeviceBatch::Impl::make_state(impl_->ctx, std::move(*batch));
  return std::unique_ptr<DeviceBatch>(new DeviceBatch(std::move(handle)));
}

void Fragment::push_device(std::uint64_t stream_id, DeviceBatch& batch)
{
  auto& impl = *impl_;
  if (!impl.fragment) { throw std::logic_error("Fragment: build() must run before push_device()"); }
  if (!impl.fragment->accepts_input()) {
    throw std::logic_error("Fragment: push_device() must be called before run()");
  }
  impl.require_no_failed_push("push_device()");
  if (impl.fragment->find_input(stream_id) == nullptr) {
    throw std::invalid_argument("push_device: input stream " + std::to_string(stream_id) +
                                " was never declared on this fragment");
  }
  auto& state = batch.impl_->require("push_device()");
  if (batch.impl_->ctx != &impl.ctx) {
    throw std::invalid_argument("push_device: the batch belongs to another Context");
  }
  if (batch.impl_->state.use_count() > 1) {
    throw std::logic_error(
      "push_device: an Arrow device array exported from this batch is still alive; release it "
      "before giving the batch to the engine");
  }
  auto const ingest_gpu = impl.fragment->input_memory_space().get_device_id();
  if (state.gpu_id != ingest_gpu) {
    throw std::invalid_argument("push_device: the batch is on GPU " + std::to_string(state.gpu_id) +
                                " but this fragment ingests on GPU " + std::to_string(ingest_gpu));
  }
  // push_input checks the column count and cuDF types and throws before taking the batch.
  if (!impl.fragment->push_input(stream_id, state.batch)) {
    throw std::runtime_error("push_device: input stream " + std::to_string(stream_id) +
                             " refused the batch; it had already ended");
  }
  // The engine owns the data now and may spill or consume it: the handle lets go of its view.
  batch.impl_->state.reset();
}

void Fragment::push_arrow_device(std::uint64_t stream_id,
                                 std::uintptr_t device_array_addr,
                                 std::uintptr_t schema_addr)
{
  // Take the array over before any check, so the caller's copy is released on every path.
  auto owner = std::make_shared<imported_device_array>();
  if (auto* caller = reinterpret_cast<ArrowDeviceArray*>(device_array_addr)) {
    owner->array          = *caller;
    caller->array.release = nullptr;
  }
  if (device_array_addr == 0 || schema_addr == 0) {
    throw std::invalid_argument("push_arrow_device: null ArrowDeviceArray or ArrowSchema address");
  }
  if (owner->array.array.release == nullptr) {
    throw std::invalid_argument("push_arrow_device: the ArrowDeviceArray is already released");
  }
  auto& impl = *impl_;
  if (!impl.fragment) {
    throw std::logic_error("Fragment: build() must run before push_arrow_device()");
  }
  if (!impl.fragment->accepts_input()) {
    throw std::logic_error("Fragment: push_arrow_device() must be called before run()");
  }
  impl.require_no_failed_push("push_arrow_device()");
  auto const* declared = impl.fragment->find_input(stream_id);
  if (declared == nullptr) {
    throw std::invalid_argument("push_arrow_device: input stream " + std::to_string(stream_id) +
                                " was never declared on this fragment");
  }
  if (owner->array.device_type != ARROW_DEVICE_CUDA) {
    throw std::invalid_argument("push_arrow_device: device_type " +
                                std::to_string(owner->array.device_type) +
                                " is not ARROW_DEVICE_CUDA");
  }
  auto& space = impl.fragment->input_memory_space();
  if (owner->array.device_id != space.get_device_id()) {
    throw std::invalid_argument(
      "push_arrow_device: the array is on device " + std::to_string(owner->array.device_id) +
      " but this fragment ingests on GPU " + std::to_string(space.get_device_id()));
  }
  rmm::cuda_set_device_raii const device_guard{rmm::cuda_device_id{space.get_device_id()}};
  auto const stream  = cudf::get_default_stream();
  auto const mr      = space.get_default_allocator();
  auto const* schema = reinterpret_cast<const ArrowSchema*>(schema_addr);
  owner->view        = cudf::from_arrow_device(schema, &owner->array, stream, mr);
  auto const view    = *owner->view;

  auto const& types = declared->types;
  if (static_cast<std::size_t>(view.num_columns()) != types.size()) {
    throw std::invalid_argument("push_arrow_device: stream " + std::to_string(stream_id) +
                                " declares " + std::to_string(types.size()) +
                                " columns but the array has " + std::to_string(view.num_columns()));
  }
  bool exact = true;
  for (std::size_t i = 0; i < types.size(); ++i) {
    exact = exact && view.column(static_cast<cudf::size_type>(i)).type() ==
                       sirius::require_cudf_type(types[i]);
  }

  std::shared_ptr<cucascade::data_batch> data;
  if (exact) {
    // Zero-copy: the batch is a view over the embedder's device buffers, which `owner` keeps
    // alive (and releases) for as long as the engine holds the batch.
    std::size_t bytes = 0;
    for (auto const& column : view) {
      bytes += column_view_bytes(column, stream);
    }
    synchronize_stream(stream);
    data = sirius::make_data_batch_from_view(
      view, owner, bytes, space, stream, sirius::telemetry::batch_telemetry_info{});
  } else {
    std::vector<std::unique_ptr<cudf::column>> columns;
    columns.reserve(types.size());
    for (std::size_t i = 0; i < types.size(); ++i) {
      auto const column   = view.column(static_cast<cudf::size_type>(i));
      auto const expected = sirius::require_cudf_type(types[i]);
      if (column.type() == expected) {
        columns.push_back(std::make_unique<cudf::column>(column, stream, mr));
      } else if (cudf::is_fixed_point(column.type()) && cudf::is_fixed_point(expected)) {
        columns.push_back(cudf::cast(column, expected, stream, mr));
      } else {
        throw std::invalid_argument("push_arrow_device: stream " + std::to_string(stream_id) +
                                    " column " + std::to_string(i) + " has cuDF type " +
                                    std::to_string(static_cast<int>(column.type().id())) +
                                    ", declared " + types[i].to_string());
      }
    }
    data = sirius::make_data_batch(
      cudf::table(std::move(columns)), space, stream, sirius::telemetry::batch_telemetry_info{});
    synchronize_stream(stream);
  }
  if (!impl.fragment->push_input(stream_id, std::move(data))) {
    throw std::runtime_error("push_arrow_device: input stream " + std::to_string(stream_id) +
                             " refused the batch; it had already ended");
  }
}

std::unique_ptr<std::vector<std::string>> Fragment::result_names() const
{
  impl_->require_built("result_names()");
  if (!impl_->fragment->is_result()) {
    throw sirius::invalid_input_exception(
      "Fragment: result_names() is only valid on a result fragment (no output streams)");
  }
  return std::make_unique<std::vector<std::string>>(impl_->fragment->result_names());
}

std::unique_ptr<std::vector<std::string>> Fragment::result_types() const
{
  impl_->require_built("result_types()");
  if (!impl_->fragment->is_result()) {
    throw sirius::invalid_input_exception(
      "Fragment: result_types() is only valid on a result fragment (no output streams)");
  }
  auto types = std::make_unique<std::vector<std::string>>();
  for (const auto& type : impl_->fragment->sink_types()) {
    types->push_back(type.to_string());
  }
  return types;
}

// ---------------------------------------------------------------------------
// DeviceBatch
// ---------------------------------------------------------------------------

DeviceBatch::DeviceBatch(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}

DeviceBatch::~DeviceBatch() = default;

bool DeviceBatch::empty() const noexcept { return impl_->state == nullptr; }

std::uint64_t DeviceBatch::num_rows() const
{ return static_cast<std::uint64_t>(impl_->require("num_rows()").view.num_rows()); }

std::uint32_t DeviceBatch::num_columns() const
{ return static_cast<std::uint32_t>(impl_->require("num_columns()").view.num_columns()); }

int DeviceBatch::gpu_id() const { return impl_->require("gpu_id()").gpu_id; }

std::uint64_t DeviceBatch::size_bytes() const { return impl_->require("size_bytes()").bytes; }

std::uintptr_t DeviceBatch::table_view_addr() const
{ return reinterpret_cast<std::uintptr_t>(&impl_->require("table_view_addr()").view); }

void DeviceBatch::export_arrow_device(std::uintptr_t out_device_array_addr,
                                      std::uintptr_t out_schema_addr,
                                      const std::vector<std::string>& names) const
{
  auto& state = impl_->require("export_arrow_device()");
  if (out_device_array_addr == 0) {
    throw std::invalid_argument("export_arrow_device: null ArrowDeviceArray address");
  }
  auto const columns = static_cast<std::size_t>(state.view.num_columns());
  if (!names.empty() && names.size() != columns) {
    throw std::invalid_argument("export_arrow_device: " + std::to_string(names.size()) +
                                " names for " + std::to_string(columns) + " columns");
  }
  rmm::cuda_set_device_raii const device_guard{rmm::cuda_device_id{state.gpu_id}};
  auto const stream = cudf::get_default_stream();
  auto const mr     = impl_->ctx->gpu_space(state.gpu_id).get_default_allocator();

  cudf::unique_schema_t schema{nullptr, [](ArrowSchema*) {}};
  if (out_schema_addr != 0) {
    std::vector<cudf::column_metadata> metadata;
    metadata.reserve(columns);
    for (std::size_t i = 0; i < columns; ++i) {
      metadata.push_back(metadata_of(state.view.column(static_cast<cudf::size_type>(i)),
                                     names.empty() ? "col_" + std::to_string(i) : names[i]));
    }
    schema = cudf::to_arrow_schema(state.view, metadata);
  }

  auto holder   = std::make_unique<exported_device_array>();
  holder->inner = cudf::to_arrow_device(state.view, stream, mr);
  synchronize_stream(stream);
  holder->state = impl_->state;

  auto* out               = reinterpret_cast<ArrowDeviceArray*>(out_device_array_addr);
  *out                    = *holder->inner;
  out->array.release      = release_exported_device_array;
  out->array.private_data = holder.release();
  if (schema) {
    // Move the schema's contents out; cuDF's deleter then frees only the emptied struct.
    *reinterpret_cast<ArrowSchema*>(out_schema_addr) = *schema;
    schema->release                                  = nullptr;
  }
}

std::unique_ptr<DeviceBatch> make_device_batch_from_table_addr(Context& context,
                                                               std::uintptr_t cudf_table_addr,
                                                               int gpu_id)
{
  if (cudf_table_addr == 0) {
    throw std::invalid_argument("make_device_batch: null cudf::table address");
  }
  auto& ctx   = *context.impl_;
  auto& space = ctx.gpu_space(gpu_id);
  rmm::cuda_set_device_raii const device_guard{rmm::cuda_device_id{gpu_id}};
  auto const stream = cudf::get_default_stream();
  // The embedder's writer is unknown: make sure its work is done before the engine reads.
  synchronize_stream(stream);
  auto batch  = sirius::make_data_batch(std::move(*reinterpret_cast<cudf::table*>(cudf_table_addr)),
                                        space,
                                        stream,
                                        sirius::telemetry::batch_telemetry_info{});
  auto handle = std::make_unique<DeviceBatch::Impl>();
  handle->ctx = &ctx;
  handle->state = DeviceBatch::Impl::make_state(ctx, std::move(batch));
  return std::unique_ptr<DeviceBatch>(new DeviceBatch(std::move(handle)));
}

// ---------------------------------------------------------------------------
// PreparedFragment
// ---------------------------------------------------------------------------

struct PreparedFragment::Impl {
  explicit Impl(Context::Impl& ctx_p)
    : ctx(ctx_p),
      declarations(new Fragment(std::make_unique<Fragment::Impl>(ctx_p, /*counted=*/false)))
  {
  }

  Context::Impl& ctx;
  // Guards everything below; prepare() and new_run() are not concurrent with each other.
  std::mutex mutex;
  // Holds the declare_* calls; never built.
  std::unique_ptr<Fragment> declarations;
  bool prepared{false};
  // Serialized Substrait Plan and its scan inputs (byte ranges, remote paths), parsed once.
  std::string serialized;
  sirius::planner::scan_plan_inputs scan_inputs;
  // The plan bound and optimized by prepare(); each run starts from a copy. Null when the
  // plan cannot be copied, in which case each run lowers `serialized` again.
  duckdb::unique_ptr<duckdb::LogicalOperator> plan;
  duckdb::vector<duckdb::Identifier> names;
  duckdb::vector<duckdb::LogicalType> types;
  std::vector<std::string> output_names;
  std::vector<std::string> output_types;
  std::atomic<std::uint64_t> runs{0};

  void require_unprepared(const char* what) const
  {
    if (prepared) {
      throw sirius::invalid_input_exception(std::string("PreparedFragment: ") + what +
                                            " must be called before prepare()");
    }
  }
  void require_prepared(const char* what) const
  {
    if (!prepared) {
      throw std::logic_error(std::string("PreparedFragment: prepare() must run before ") + what);
    }
  }

  Fragment::Impl& declared() { return *declarations->impl_; }

  // The binder a run uses: a copy of the prepared plan, or a fresh lowering.
  sirius::exec::bound_plan bind_run(const ObjectStoreScopeSet& scopes)
  {
    install_scan_inputs(*ctx.conn->context, scan_inputs, declared().row_groups, scopes);
    if (!plan) { return bind_substrait(*ctx.conn, serialized); }
    auto copy = plan->Copy(*ctx.conn->context);
    copy->ResolveOperatorTypes();
    return {std::move(copy), make_prepared(names, types)};
  }

  // A built Fragment over the declarations, bound by `bind`.
  std::unique_ptr<Fragment> build_run(const Fragment::Impl::plan_binder& bind, bool counted)
  {
    auto run =
      std::unique_ptr<Fragment>(new Fragment(std::make_unique<Fragment::Impl>(ctx, counted)));
    run->impl_->copy_declarations(declared());
    run->impl_->build_with(bind);
    return run;
  }

  void prepare(const std::string& plan_text, bool json);
};

void PreparedFragment::Impl::prepare(const std::string& plan_text, bool json)
{
  std::lock_guard<std::mutex> lock(mutex);
  if (prepared) { throw sirius::invalid_input_exception("PreparedFragment: already prepared"); }

  auto text   = serialized_plan_of(plan_text, json);
  auto inputs = sirius::planner::inspect_scan_plan_inputs(text);
  // SIRIUS_FFI_PREPARED_REPLAN=1 forces every run to lower the plan again (diagnostics).
  auto const* force_env   = std::getenv("SIRIUS_FFI_PREPARED_REPLAN");
  bool const force_replan = force_env != nullptr && *force_env != '\0' && *force_env != '0';

  // Validate by building (never running) a fragment from a fresh lowering: this is the build
  // every run repeats, so a plan the engine cannot run fails here. The same lowering yields the
  // optimized logical plan that runs copy.
  duckdb::unique_ptr<duckdb::LogicalOperator> bound_copy;
  duckdb::vector<duckdb::Identifier> bound_names;
  duckdb::vector<duckdb::LogicalType> bound_types;
  auto validated = build_run(
    [&](const ObjectStoreScopeSet& scopes) {
      install_scan_inputs(*ctx.conn->context, inputs, declared().row_groups, scopes);
      auto bound  = bind_substrait(*ctx.conn, text);
      bound_names = bound.prepared->names;
      bound_types = bound.prepared->types;
      if (!force_replan) {
        try {
          bound_copy = bound.plan->Copy(*ctx.conn->context);
        } catch (const std::exception& e) {
          SIRIUS_LOG_INFO("[sirius_ffi] prepared fragment will re-lower per run: {}", e.what());
          bound_copy.reset();
        }
      }
      return bound;
    },
    /*counted=*/false);

  std::vector<std::string> out_names;
  std::vector<std::string> out_types;
  for (const auto& type : validated->impl_->fragment->sink_types()) {
    out_types.push_back(type.to_string());
  }
  if (validated->impl_->fragment->is_result()) {
    out_names = validated->impl_->fragment->result_names();
  }
  validated.reset();

  // Commit, then prove that a run built from a copy plans too; if it does not, fall back to
  // re-lowering (which the validation above already proved).
  serialized   = std::move(text);
  scan_inputs  = std::move(inputs);
  plan         = std::move(bound_copy);
  names        = std::move(bound_names);
  types        = std::move(bound_types);
  output_names = std::move(out_names);
  output_types = std::move(out_types);
  if (plan) {
    try {
      (void)build_run([this](const ObjectStoreScopeSet& scopes) { return bind_run(scopes); },
                      /*counted=*/false);
    } catch (const std::exception& e) {
      SIRIUS_LOG_INFO(
        "[sirius_ffi] prepared fragment will re-lower per run (a copied plan did "
        "not plan): {}",
        e.what());
      plan.reset();
    }
  }
  prepared = true;
}

PreparedFragment::PreparedFragment(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}

PreparedFragment::~PreparedFragment() = default;

void PreparedFragment::declare_input_column(std::uint64_t stream_id,
                                            const std::string& name,
                                            const std::string& type)
{
  std::lock_guard<std::mutex> lock(impl_->mutex);
  impl_->require_unprepared("declare_input_column");
  impl_->declarations->declare_input_column(stream_id, name, type);
}

void PreparedFragment::declare_input_sender(std::uint64_t stream_id, std::uint32_t sender_id)
{
  std::lock_guard<std::mutex> lock(impl_->mutex);
  impl_->require_unprepared("declare_input_sender");
  impl_->declarations->declare_input_sender(stream_id, sender_id);
}

void PreparedFragment::declare_input_cardinality(std::uint64_t stream_id, std::uint64_t rows)
{
  std::lock_guard<std::mutex> lock(impl_->mutex);
  impl_->require_unprepared("declare_input_cardinality");
  impl_->declarations->declare_input_cardinality(stream_id, rows);
}

void PreparedFragment::declare_output(std::uint64_t stream_id)
{
  std::lock_guard<std::mutex> lock(impl_->mutex);
  impl_->require_unprepared("declare_output");
  impl_->declarations->declare_output(stream_id);
}

void PreparedFragment::declare_output_broadcast()
{
  std::lock_guard<std::mutex> lock(impl_->mutex);
  impl_->require_unprepared("declare_output_broadcast");
  impl_->declarations->declare_output_broadcast();
}

void PreparedFragment::declare_output_hash_key(std::uint32_t column_index)
{
  std::lock_guard<std::mutex> lock(impl_->mutex);
  impl_->require_unprepared("declare_output_hash_key");
  impl_->declarations->declare_output_hash_key(column_index);
}

void PreparedFragment::declare_parquet_row_groups(const std::string& path,
                                                  const std::vector<std::int32_t>& row_groups)
{
  std::lock_guard<std::mutex> lock(impl_->mutex);
  impl_->require_unprepared("declare_parquet_row_groups");
  impl_->declarations->declare_parquet_row_groups(path, row_groups);
}

void PreparedFragment::prepare(const std::string& substrait_plan)
{ impl_->prepare(substrait_plan, /*json=*/false); }

void PreparedFragment::prepare_json(const std::string& json_plan)
{ impl_->prepare(json_plan, /*json=*/true); }

std::unique_ptr<Fragment> PreparedFragment::new_run()
{
  std::lock_guard<std::mutex> lock(impl_->mutex);
  impl_->require_prepared("new_run()");
  auto run =
    impl_->build_run([this](const ObjectStoreScopeSet& scopes) { return impl_->bind_run(scopes); },
                     /*counted=*/true);
  impl_->runs.fetch_add(1);
  return run;
}

bool PreparedFragment::replans() const
{
  std::lock_guard<std::mutex> lock(impl_->mutex);
  impl_->require_prepared("replans()");
  return impl_->plan == nullptr;
}

std::uint64_t PreparedFragment::run_count() const noexcept { return impl_->runs.load(); }

std::unique_ptr<std::vector<std::string>> PreparedFragment::output_names() const
{
  std::lock_guard<std::mutex> lock(impl_->mutex);
  impl_->require_prepared("output_names()");
  return std::make_unique<std::vector<std::string>>(impl_->output_names);
}

std::unique_ptr<std::vector<std::string>> PreparedFragment::output_types() const
{
  std::lock_guard<std::mutex> lock(impl_->mutex);
  impl_->require_prepared("output_types()");
  return std::make_unique<std::vector<std::string>>(impl_->output_types);
}

std::unique_ptr<PreparedFragment> make_prepared_fragment(Context& context)
{
  return std::unique_ptr<PreparedFragment>(
    new PreparedFragment(std::make_unique<PreparedFragment::Impl>(*context.impl_)));
}

// ---------------------------------------------------------------------------
// Error classification
// ---------------------------------------------------------------------------

namespace {

bool contains(std::string_view text, std::string_view token)
{ return text.find(token) != std::string_view::npos; }

// Category of a failure known only by its text (it crossed a task boundary as a message).
ErrorCategory classify_message(std::string_view what) noexcept
{
  if (contains(what, kHostAllocatorToken) || contains(what, "fixed_size_host_memory_resource")) {
    return ErrorCategory::kHostOutOfMemory;
  }
  if (contains(what, "cudaErrorMemoryAllocation") || contains(what, "out_of_memory") ||
      contains(what, "not enough capacity to allocate memory") ||
      contains(what, "std::bad_alloc: CUDA")) {
    return ErrorCategory::kDeviceOutOfMemory;
  }
  if (contains(what, "Out of Memory Error") || contains(what, "std::bad_alloc")) {
    return ErrorCategory::kHostOutOfMemory;
  }
  if (contains(what, "CUDA error") || contains(what, "cudaError")) {
    return ErrorCategory::kDeviceError;
  }
  return ErrorCategory::kInternal;
}

ErrorCategory classify_std_exception(const std::exception& e)
{
  if (dynamic_cast<const sirius::not_implemented_exception*>(&e) != nullptr ||
      dynamic_cast<const cudf::data_type_error*>(&e) != nullptr) {
    return ErrorCategory::kUnsupportedPlan;
  }
  if (dynamic_cast<const cudf::cuda_error*>(&e) != nullptr ||
      dynamic_cast<const rmm::cuda_error*>(&e) != nullptr ||
      dynamic_cast<const cucascade::cuda_error*>(&e) != nullptr) {
    return ErrorCategory::kDeviceError;
  }
  // cuDF's and rmm's logic errors are broken invariants, not caller mistakes.
  if (dynamic_cast<const cudf::logic_error*>(&e) != nullptr ||
      dynamic_cast<const rmm::logic_error*>(&e) != nullptr ||
      dynamic_cast<const sirius::internal_exception*>(&e) != nullptr) {
    return ErrorCategory::kInternal;
  }
  if (dynamic_cast<const sirius::invalid_input_exception*>(&e) != nullptr ||
      dynamic_cast<const std::invalid_argument*>(&e) != nullptr ||
      dynamic_cast<const std::out_of_range*>(&e) != nullptr ||
      dynamic_cast<const std::overflow_error*>(&e) != nullptr ||
      dynamic_cast<const std::logic_error*>(&e) != nullptr) {
    return ErrorCategory::kInvalidArgument;
  }
  // DuckDB exceptions (and engine failures reported through a QueryResult) carry a type.
  duckdb::ErrorData const error(e);
  switch (error.Type()) {
    case duckdb::ExceptionType::INTERRUPT: return ErrorCategory::kCancelled;
    case duckdb::ExceptionType::OUT_OF_MEMORY: return ErrorCategory::kHostOutOfMemory;
    case duckdb::ExceptionType::NOT_IMPLEMENTED:
    case duckdb::ExceptionType::PERMISSION: return ErrorCategory::kUnsupportedPlan;
    case duckdb::ExceptionType::INVALID_INPUT:
    case duckdb::ExceptionType::BINDER:
    case duckdb::ExceptionType::PARSER:
    case duckdb::ExceptionType::CATALOG:
    case duckdb::ExceptionType::CONVERSION:
    case duckdb::ExceptionType::INVALID_TYPE:
    case duckdb::ExceptionType::OUT_OF_RANGE:
    case duckdb::ExceptionType::MISMATCH_TYPE:
    case duckdb::ExceptionType::IO:
    case duckdb::ExceptionType::SYNTAX:
    case duckdb::ExceptionType::PARAMETER_NOT_RESOLVED:
    case duckdb::ExceptionType::PARAMETER_NOT_ALLOWED:
    case duckdb::ExceptionType::SERIALIZATION: return ErrorCategory::kInvalidArgument;
    default: break;
  }
  return classify_message(e.what() != nullptr ? e.what() : "");
}

}  // namespace

ErrorCategory classify_current_exception() noexcept
{
  if (!std::current_exception()) { return ErrorCategory::kInternal; }
  try {
    try {
      throw;
    } catch (const host_allocator_out_of_memory&) {
      return ErrorCategory::kHostOutOfMemory;
    } catch (const cucascade::memory::cucascade_out_of_memory&) {
      return ErrorCategory::kDeviceOutOfMemory;
    } catch (const rmm::bad_alloc& e) {
      // rmm raises the same types for device memory and for the pinned host pools.
      auto const from_text = classify_message(e.what() != nullptr ? e.what() : "");
      return from_text == ErrorCategory::kHostOutOfMemory ? from_text
                                                          : ErrorCategory::kDeviceOutOfMemory;
    } catch (const std::bad_alloc&) {
      return ErrorCategory::kHostOutOfMemory;
    } catch (const std::exception& e) {
      return classify_std_exception(e);
    } catch (...) {
      return ErrorCategory::kInternal;
    }
  } catch (...) {
    // Classification itself failed (for example out of memory while parsing the message).
    return ErrorCategory::kInternal;
  }
}

const char* error_category_name(ErrorCategory category) noexcept
{
  switch (category) {
    case ErrorCategory::kInvalidArgument: return "invalid_argument";
    case ErrorCategory::kUnsupportedPlan: return "unsupported_plan";
    case ErrorCategory::kDeviceOutOfMemory: return "device_out_of_memory";
    case ErrorCategory::kHostOutOfMemory: return "host_out_of_memory";
    case ErrorCategory::kDeviceError: return "device_error";
    case ErrorCategory::kCancelled: return "cancelled";
    case ErrorCategory::kInternal: break;
  }
  return "internal";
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
