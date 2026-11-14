/*
 * Copyright 2026, Sirius Contributors.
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

// The sirius::ffi additions a QueryAccel backend needs (docs/ffi_queryaccel_additions.md):
// an embedder host allocator and memory statistics, the per-GPU device resource, prepared
// (re-executable) fragments, binary Substrait on every plan entry point, device-side results and
// inputs, parquet row-group selection, error classification, cache/pool control, the leak
// report and cancellation. Public FFI only, plus cudf/rmm for the device-side checks.

#include "exec/arrow_result_stream.hpp"  // sirius::exec::export_arrow_result (Arrow test inputs)
#include "sirius/ffi.hpp"
#include "sirius/ffi_device.hpp"
#include "sirius_ffi_testing.hpp"
#include "utils/parquet_fixture_utils.hpp"

#include <cudf/column/column_factories.hpp>
#include <cudf/filling.hpp>
#include <cudf/scalar/scalar_factories.hpp>
#include <cudf/table/table.hpp>
#include <cudf/utilities/default_stream.hpp>

#include <rmm/cuda_device.hpp>
#include <rmm/device_buffer.hpp>

#include <cuda_runtime_api.h>

#include <catch.hpp>
#include <duckdb.hpp>  // IWYU pragma: keep
#include <duckdb/common/arrow/arrow.hpp>
#include <google/protobuf/util/json_util.h>  // DuckDB-vendored: duckdb::google::protobuf
#include <substrait/plan.pb.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <mutex>
#include <numeric>
#include <optional>
#include <set>
#include <source_location>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

// The Arrow C device data interface (ABI-stable; the spec asks consumers to copy it).
#ifndef ARROW_C_DEVICE_DATA_INTERFACE
#define ARROW_C_DEVICE_DATA_INTERFACE
typedef int32_t ArrowDeviceType;  // NOLINT(modernize-use-using)
#define ARROW_DEVICE_CPU  1
#define ARROW_DEVICE_CUDA 2
struct ArrowDeviceArray {
  struct ArrowArray array;
  int64_t device_id;
  ArrowDeviceType device_type;
  void* sync_event;
  int64_t reserved[3];
};
#endif  // ARROW_C_DEVICE_DATA_INTERFACE

namespace fs  = std::filesystem;
namespace ffi = sirius::ffi;

namespace {

// SIRIUS_TEST_INTEGRATION_CONFIG when set (a byte-capped config), else the scan tests' 2 GB one.
std::string config_path()
{
  if (auto const* path = std::getenv("SIRIUS_TEST_INTEGRATION_CONFIG"); path && *path) {
    return path;
  }
  std::source_location loc = std::source_location::current();
  return (fs::path(loc.file_name()).parent_path().parent_path() / "scan" / "memory.yaml").string();
}

std::unique_ptr<ffi::Context> make_context(ffi::HostAllocator allocator = {})
{
  ffi::ContextOptions options;
  options.config_path    = config_path();
  options.host_allocator = allocator;
  return ffi::make_context_with_options(options);
}

// --- plans -------------------------------------------------------------------------------------

std::string serialize(substrait::Plan const& plan)
{
  std::string bytes;
  REQUIRE(plan.SerializeToString(&bytes));
  return bytes;
}

std::string to_json(std::string const& plan_bytes)
{
  substrait::Plan plan;
  REQUIRE(plan.ParseFromString(plan_bytes));
  std::string json;
  REQUIRE(duckdb::google::protobuf::util::MessageToJsonString(plan, &json).ok());
  return json;
}

constexpr auto kNullable = ::substrait::Type_Nullability_NULLABILITY_NULLABLE;

substrait::Rel file_read(std::string const& path)
{
  substrait::Rel rel;
  auto* item = rel.mutable_read()->mutable_local_files()->add_items();
  item->set_uri_file(path);
  item->mutable_parquet();
  return rel;
}

substrait::Rel stream_read(std::uint64_t stream_id)
{
  substrait::Rel rel;
  auto* read = rel.mutable_read();
  read->mutable_named_table()->add_names(*ffi::stream_view_name(stream_id));
  auto* schema = read->mutable_base_schema();
  schema->add_names("a");
  auto* st = schema->mutable_struct_();
  st->set_nullability(::substrait::Type_Nullability_NULLABILITY_REQUIRED);
  st->add_types()->mutable_i64()->set_nullability(kNullable);
  return rel;
}

// SELECT a FROM <read>.
std::string scan_plan(substrait::Rel const& read)
{
  substrait::Plan plan;
  auto* root = plan.add_relations()->mutable_root();
  root->add_names("a");
  *root->mutable_input() = read;
  return serialize(plan);
}

// SELECT count(*), sum(a), min(a), max(a) FROM <read>.
std::string aggregate_plan(substrait::Rel const& read)
{
  substrait::Plan plan;
  auto* root            = plan.add_relations()->mutable_root();
  auto* agg             = root->mutable_input()->mutable_aggregate();
  *agg->mutable_input() = read;
  agg->add_groupings();
  std::uint32_t anchor = 0;
  for (auto const* function : {"count", "sum", "min", "max"}) {
    ++anchor;
    auto* fn = plan.add_extensions()->mutable_extension_function();
    fn->set_function_anchor(anchor);
    fn->set_name(function);
    root->add_names(std::string(function) + "_a");
    auto* call = agg->add_measures()->mutable_measure();
    call->set_function_reference(anchor);
    if (anchor > 1) {
      auto* ref = call->add_arguments()->mutable_value()->mutable_selection();
      ref->mutable_direct_reference()->mutable_struct_field()->set_field(0);
      ref->mutable_root_reference();
    }
  }
  return serialize(plan);
}

// --- data --------------------------------------------------------------------------------------

constexpr std::int64_t kRows = 30000;

// `a` = 0..kRows-1 in row groups of a few thousand rows.
void write_parquet(std::string const& path, std::int64_t rows = kRows)
{
  sirius::test::scoped_sirius_disable disable;
  duckdb::DuckDB db(nullptr);
  duckdb::Connection con(db);
  auto copied =
    con.Query("COPY (SELECT range::BIGINT AS a FROM range(" + std::to_string(rows) + ")) TO " +
              sirius::test::sql_literal(path) + " (FORMAT PARQUET, ROW_GROUP_SIZE 4096)");
  REQUIRE(copied);
  REQUIRE_FALSE(copied->HasError());
}

// Row counts of the file's row groups, in footer order.
std::vector<std::int64_t> row_group_sizes(std::string const& path)
{
  sirius::test::scoped_sirius_disable disable;
  duckdb::DuckDB db(nullptr);
  duckdb::Connection con(db);
  auto result = con.Query("SELECT row_group_id, min(row_group_num_rows) FROM parquet_metadata(" +
                          sirius::test::sql_literal(path) + ") GROUP BY 1 ORDER BY 1");
  REQUIRE_FALSE(result->HasError());
  std::vector<std::int64_t> sizes;
  for (duckdb::idx_t r = 0; r < result->RowCount(); ++r) {
    sizes.push_back(result->Collection().GetValue(1, r).GetValue<std::int64_t>());
  }
  return sizes;
}

std::vector<std::int64_t> iota(std::int64_t from, std::int64_t to)
{
  std::vector<std::int64_t> out(static_cast<std::size_t>(to - from));
  std::iota(out.begin(), out.end(), from);
  return out;
}

// A CPU-only DuckDB whose query results become Arrow input streams.
struct arrow_source {
  std::unique_ptr<duckdb::DuckDB> db;
  std::unique_ptr<duckdb::Connection> con;

  arrow_source()
  {
    sirius::test::scoped_sirius_disable disable;
    db  = std::make_unique<duckdb::DuckDB>(nullptr);
    con = std::make_unique<duckdb::Connection>(*db);
  }

  // `a` BIGINT = from..to-1.
  ArrowArrayStream range(std::int64_t from, std::int64_t to)
  {
    sirius::test::scoped_sirius_disable disable;
    auto result = con->Query("SELECT i::BIGINT AS a FROM range(" + std::to_string(from) + ", " +
                             std::to_string(to) + ") r(i)");
    REQUIRE_FALSE(result->HasError());
    ArrowArrayStream out{};
    sirius::exec::export_arrow_result(std::move(result), out, 1u << 20);
    return out;
  }
};

void push_range(ffi::Fragment& fragment, arrow_source& source, std::int64_t from, std::int64_t to)
{
  auto stream = source.range(from, to);
  fragment.push_arrow(0, reinterpret_cast<std::uintptr_t>(&stream), 0);
  REQUIRE(stream.release == nullptr);
}

// --- results -----------------------------------------------------------------------------------

struct host_result {
  std::vector<std::vector<std::int64_t>> columns;  // BIGINT columns (HUGEINT sums as low word)
  std::vector<const void*> buffers;                // every data buffer pointer seen
  std::vector<std::string> names;
};

// Drain a stream of integer columns. `on_batch` sees each batch before it is released.
host_result drain(ArrowArrayStream& stream)
{
  host_result out;
  ArrowSchema schema{};
  REQUIRE(stream.get_schema(&stream, &schema) == 0);
  out.columns.resize(static_cast<std::size_t>(schema.n_children));
  std::vector<std::string> formats;
  for (std::int64_t c = 0; c < schema.n_children; ++c) {
    out.names.emplace_back(schema.children[c]->name);
    formats.emplace_back(schema.children[c]->format);
  }
  schema.release(&schema);
  for (;;) {
    ArrowArray batch{};
    REQUIRE(stream.get_next(&stream, &batch) == 0);
    if (batch.release == nullptr) { break; }
    for (std::int64_t c = 0; c < batch.n_children; ++c) {
      auto const* column = batch.children[c];
      REQUIRE(column->n_buffers >= 2);
      out.buffers.push_back(column->buffers[1]);
      // "l" is 8 bytes per value; decimal128 ("d:38,0", a HUGEINT sum) is 16, low word first.
      auto const width = formats[static_cast<std::size_t>(c)] == "l" ? 8 : 16;
      for (std::int64_t i = 0; i < column->length; ++i) {
        std::int64_t value = 0;
        std::memcpy(&value,
                    static_cast<const char*>(column->buffers[1]) + width * (i + column->offset),
                    sizeof(value));
        out.columns[static_cast<std::size_t>(c)].push_back(value);
      }
    }
    batch.release(&batch);
  }
  stream.release(&stream);
  return out;
}

std::vector<std::int64_t> sorted_first_column(ArrowArrayStream& stream)
{
  auto result = drain(stream);
  REQUIRE(result.columns.size() >= 1);
  std::sort(result.columns[0].begin(), result.columns[0].end());
  return result.columns[0];
}

std::vector<std::int64_t> sorted_result(ffi::Fragment& fragment)
{
  ArrowArrayStream stream{};
  fragment.result_to_arrow(reinterpret_cast<std::uintptr_t>(&stream));
  return sorted_first_column(stream);
}

// The single row of an aggregate_plan() result: count, sum, min, max.
std::vector<std::int64_t> aggregate_row(ffi::Fragment& fragment)
{
  ArrowArrayStream stream{};
  fragment.result_to_arrow(reinterpret_cast<std::uintptr_t>(&stream));
  auto const result = drain(stream);
  REQUIRE(result.columns.size() == 4);
  std::vector<std::int64_t> row;
  for (auto const& column : result.columns) {
    REQUIRE(column.size() == 1);
    row.push_back(column[0]);
  }
  return row;
}

std::vector<std::int64_t> aggregate_of(std::int64_t from, std::int64_t to)
{ return {to - from, (from + to - 1) * (to - from) / 2, from, to - 1}; }

// Copy an int64 device buffer to the host.
std::vector<std::int64_t> device_i64s(const void* device_pointer, std::int64_t rows)
{
  std::vector<std::int64_t> out(static_cast<std::size_t>(rows));
  if (rows > 0) {
    REQUIRE(cudaMemcpy(out.data(),
                       device_pointer,
                       sizeof(std::int64_t) * out.size(),
                       cudaMemcpyDeviceToHost) == cudaSuccess);
  }
  return out;
}

std::vector<std::int64_t> device_column(ffi::DeviceBatch const& batch)
{
  auto const view = ffi::table_view(batch);
  REQUIRE(view.num_columns() == 1);
  REQUIRE(view.column(0).type().id() == cudf::type_id::INT64);
  rmm::cuda_set_device_raii const guard{rmm::cuda_device_id{batch.gpu_id()}};
  return device_i64s(view.column(0).data<std::int64_t>(), view.num_rows());
}

// Drain output stream `id` of a run fragment into device batches.
std::vector<std::unique_ptr<ffi::DeviceBatch>> pull_all(ffi::Fragment& fragment, std::uint64_t id)
{
  std::vector<std::unique_ptr<ffi::DeviceBatch>> batches;
  while (auto batch = fragment.pull_device(id)) {
    batches.push_back(std::move(batch));
  }
  return batches;
}

// --- a counting host allocator -----------------------------------------------------------------

struct counting_allocator {
  std::mutex mutex;
  std::set<void*> live;
  std::atomic<std::uint64_t> allocations{0};
  std::atomic<std::uint64_t> deallocations{0};
  std::atomic<std::uint64_t> bytes{0};
  std::atomic<std::uint64_t> unknown_frees{0};
  std::atomic<bool> fail_all{false};
  // Fail only allocations with this alignment (64 = Arrow result buffers); 0 = none.
  std::atomic<std::size_t> fail_alignment{0};

  static void* allocate(void* ctx, std::size_t size, std::size_t alignment) noexcept
  {
    auto& self = *static_cast<counting_allocator*>(ctx);
    if (self.fail_all.load() || self.fail_alignment.load() == alignment) { return nullptr; }
    void* pointer = nullptr;
    if (::posix_memalign(
          &pointer, std::max(alignment, sizeof(void*)), std::max<std::size_t>(size, 1)) != 0) {
      return nullptr;
    }
    self.allocations.fetch_add(1);
    self.bytes.fetch_add(size);
    std::lock_guard lock(self.mutex);
    self.live.insert(pointer);
    return pointer;
  }

  static void deallocate(void* ctx, void* pointer, std::size_t) noexcept
  {
    auto& self = *static_cast<counting_allocator*>(ctx);
    {
      std::lock_guard lock(self.mutex);
      if (self.live.erase(pointer) == 0) { self.unknown_frees.fetch_add(1); }
    }
    self.deallocations.fetch_add(1);
    ::free(pointer);
  }

  ffi::HostAllocator callbacks() { return {this, &allocate, &deallocate}; }

  bool owns(const void* pointer)
  {
    std::lock_guard lock(mutex);
    return live.count(const_cast<void*>(pointer)) != 0;
  }

  std::size_t outstanding()
  {
    std::lock_guard lock(mutex);
    return live.size();
  }
};

template <typename F>
ffi::ErrorCategory category_of(F&& call)
{
  try {
    call();
  } catch (...) {
    return ffi::classify_current_exception();
  }
  FAIL("expected the call to throw");
  return ffi::ErrorCategory::kInternal;
}

}  // namespace

// ---------------------------------------------------------------------------
// 1. Shared allocators and memory statistics
// ---------------------------------------------------------------------------

TEST_CASE("FFI host allocator backs the host pools, DuckDB and exported Arrow buffers",
          "[isolated_context][sirius_ffi][ffi_queryaccel]")
{
  sirius::test::scratch_dir scratch("ffi_qa_host_allocator");
  auto const path = scratch.file("rows.parquet");
  write_parquet(path);

  counting_allocator allocator;
  {
    auto ctx = make_context(allocator.callbacks());

    // The pools were taken through the callbacks during bring-up.
    auto const after_bring_up = ctx->host_allocator_stats();
    REQUIRE(after_bring_up.total_allocations > 0);
    REQUIRE(after_bring_up.total_allocations == allocator.allocations.load());
    REQUIRE(after_bring_up.outstanding_allocations == allocator.outstanding());
    REQUIRE(after_bring_up.failed_allocations == 0);
    // At least one host pool (pool_size blocks) is resident.
    REQUIRE(after_bring_up.outstanding_bytes >= (64u << 20));
    INFO("unpinned pools: " << after_bring_up.unpinned_pools);
    REQUIRE(after_bring_up.unpinned_pools == 0);

    auto fragment = ffi::make_fragment(*ctx);
    fragment->build(scan_plan(file_read(path)));
    fragment->run();
    // The materialized result is held by the embedded DuckDB, which allocates through us.
    REQUIRE(allocator.allocations.load() > after_bring_up.total_allocations);

    ArrowArrayStream stream{};
    fragment->result_to_arrow(reinterpret_cast<std::uintptr_t>(&stream));
    // Check, before the batches are released, that their data buffers are ours.
    {
      ArrowSchema schema{};
      REQUIRE(stream.get_schema(&stream, &schema) == 0);
      schema.release(&schema);
      std::vector<std::int64_t> values;
      std::size_t batches = 0;
      for (;;) {
        ArrowArray batch{};
        REQUIRE(stream.get_next(&stream, &batch) == 0);
        if (batch.release == nullptr) { break; }
        ++batches;
        REQUIRE(batch.n_children == 1);
        auto const* column = batch.children[0];
        REQUIRE(allocator.owns(column->buffers[1]));
        REQUIRE(ctx->leak_report().live_export_bytes >=
                static_cast<std::uint64_t>(column->length) * 8);
        auto const* data = static_cast<const std::int64_t*>(column->buffers[1]);
        values.insert(values.end(), data + column->offset, data + column->offset + column->length);
        batch.release(&batch);
      }
      REQUIRE(batches >= 1);
      std::sort(values.begin(), values.end());
      REQUIRE(values == iota(0, kRows));
    }
    stream.release(&stream);
    REQUIRE(ctx->leak_report().live_export_bytes == 0);

    fragment.reset();
    REQUIRE(ctx->host_allocator_stats().outstanding_allocations == allocator.outstanding());
    REQUIRE(ctx->host_allocator_stats().peak_bytes >=
            ctx->host_allocator_stats().outstanding_bytes);
  }
  // Destroying the Context returns every allocation, each exactly once.
  REQUIRE(allocator.outstanding() == 0);
  REQUIRE(allocator.unknown_frees.load() == 0);
  REQUIRE(allocator.allocations.load() == allocator.deallocations.load());
}

TEST_CASE("FFI host allocator export copies strings, validity bitmaps and empty results",
          "[isolated_context][sirius_ffi][ffi_queryaccel]")
{
  sirius::test::scratch_dir scratch("ffi_qa_host_allocator_strings");
  auto const path                    = scratch.file("strings.parquet");
  constexpr std::int64_t kStringRows = 10000;
  {
    sirius::test::scoped_sirius_disable disable;
    duckdb::DuckDB db(nullptr);
    duckdb::Connection con(db);
    // s is NULL on every third row, else 'v<a>' (so the lengths vary).
    auto copied = con.Query(
      "COPY (SELECT i::BIGINT AS a, CASE WHEN i % 3 = 0 THEN NULL ELSE 'v' || i END AS s "
      "FROM range(" +
      std::to_string(kStringRows) + ") r(i)) TO " + sirius::test::sql_literal(path) +
      " (FORMAT PARQUET, ROW_GROUP_SIZE 4096)");
    REQUIRE_FALSE(copied->HasError());
  }
  // SELECT a, s FROM <file>.
  auto const plan_of = [](std::string const& file) {
    substrait::Plan plan;
    auto* root = plan.add_relations()->mutable_root();
    root->add_names("a");
    root->add_names("s");
    *root->mutable_input() = file_read(file);
    return serialize(plan);
  };

  counting_allocator allocator;
  {
    auto ctx = make_context(allocator.callbacks());
    ArrowArrayStream stream{};
    ctx->execute_substrait(plan_of(path), reinterpret_cast<std::uintptr_t>(&stream));
    ArrowSchema schema{};
    REQUIRE(stream.get_schema(&stream, &schema) == 0);
    REQUIRE(schema.n_children == 2);
    std::string const string_format = schema.children[1]->format;
    REQUIRE((string_format == "u" || string_format == "U"));
    schema.release(&schema);

    std::int64_t rows = 0, nulls = 0;
    for (;;) {
      ArrowArray batch{};
      REQUIRE(stream.get_next(&stream, &batch) == 0);
      if (batch.release == nullptr) { break; }
      auto const* ids     = batch.children[0];
      auto const* strings = batch.children[1];
      REQUIRE(strings->n_buffers == 3);
      // Validity, offsets and characters all come from the allocator.
      REQUIRE(allocator.owns(ids->buffers[1]));
      REQUIRE(allocator.owns(strings->buffers[0]));
      REQUIRE(allocator.owns(strings->buffers[1]));
      REQUIRE(allocator.owns(strings->buffers[2]));
      auto const* id_values = static_cast<const std::int64_t*>(ids->buffers[1]);
      auto const* validity  = static_cast<const std::uint8_t*>(strings->buffers[0]);
      auto const* chars     = static_cast<const char*>(strings->buffers[2]);
      for (std::int64_t r = 0; r < batch.length; ++r) {
        auto const id    = id_values[r + ids->offset];
        auto const i     = r + strings->offset;
        bool const valid = ((validity[i / 8] >> (i % 8)) & 1) != 0;
        REQUIRE(valid == (id % 3 != 0));
        if (!valid) {
          ++nulls;
        } else if (string_format == "u") {
          auto const* offsets = static_cast<const std::int32_t*>(strings->buffers[1]);
          REQUIRE(std::string(chars + offsets[i], chars + offsets[i + 1]) ==
                  "v" + std::to_string(id));
        } else {
          auto const* offsets = static_cast<const std::int64_t*>(strings->buffers[1]);
          REQUIRE(std::string(chars + offsets[i], chars + offsets[i + 1]) ==
                  "v" + std::to_string(id));
        }
        ++rows;
      }
      batch.release(&batch);
    }
    stream.release(&stream);
    REQUIRE(rows == kStringRows);
    REQUIRE(nulls == (kStringRows + 2) / 3);

    // A result without rows exports a schema and no batch.
    arrow_source source;
    auto fragment = ffi::make_fragment(*ctx);
    fragment->declare_input_column(0, "a", "BIGINT");
    fragment->build(scan_plan(stream_read(0)));
    push_range(*fragment, source, 0, 0);
    fragment->run();
    fragment->result_to_arrow(reinterpret_cast<std::uintptr_t>(&stream));
    auto const none = drain(stream);
    REQUIRE(none.names == std::vector<std::string>{"a"});
    REQUIRE(none.columns[0].empty());
    REQUIRE(ctx->leak_report().live_export_bytes == 0);
  }
  REQUIRE(allocator.outstanding() == 0);
  REQUIRE(allocator.unknown_frees.load() == 0);
}

TEST_CASE("FFI host allocator exhaustion is reported as host out-of-memory",
          "[isolated_context][sirius_ffi][ffi_queryaccel]")
{
  sirius::test::scratch_dir scratch("ffi_qa_host_oom");
  auto const path = scratch.file("rows.parquet");
  write_parquet(path);

  SECTION("during bring-up: the factory throws and no Context is left behind")
  {
    counting_allocator allocator;
    allocator.fail_all = true;
    REQUIRE(category_of([&] { (void)make_context(allocator.callbacks()); }) ==
            ffi::ErrorCategory::kHostOutOfMemory);
    REQUIRE(allocator.outstanding() == 0);
    // The live-Context claim was released.
    allocator.fail_all = false;
    auto ctx           = make_context(allocator.callbacks());
    REQUIRE(ctx->host_allocator_stats().failed_allocations == 0);
  }

  SECTION("while exporting a result: get_next fails and names the allocator")
  {
    counting_allocator allocator;
    {
      auto ctx      = make_context(allocator.callbacks());
      auto fragment = ffi::make_fragment(*ctx);
      fragment->build(scan_plan(file_read(path)));
      fragment->run();
      ArrowArrayStream stream{};
      fragment->result_to_arrow(reinterpret_cast<std::uintptr_t>(&stream));
      allocator.fail_alignment = 64;
      ArrowArray batch{};
      REQUIRE(stream.get_next(&stream, &batch) != 0);
      REQUIRE(batch.release == nullptr);
      std::string const error = stream.get_last_error(&stream);
      REQUIRE(error.find("sirius host allocator") != std::string::npos);
      REQUIRE(ctx->host_allocator_stats().failed_allocations >= 1);
      allocator.fail_alignment = 0;
      stream.release(&stream);
    }
    REQUIRE(allocator.outstanding() == 0);
  }

  SECTION("an allocator with only one callback is rejected")
  {
    ffi::ContextOptions options;
    options.config_path             = config_path();
    options.host_allocator.allocate = &counting_allocator::allocate;
    REQUIRE(category_of([&] { (void)ffi::make_context_with_options(options); }) ==
            ffi::ErrorCategory::kInvalidArgument);
  }
}

TEST_CASE("FFI device resource allocates from the engine's pool and shows in the statistics",
          "[isolated_context][sirius_ffi][ffi_queryaccel]")
{
  auto ctx        = make_context();
  auto const gpus = *ctx->active_gpu_ids();
  REQUIRE_FALSE(gpus.empty());
  int const gpu = gpus.front();

  auto const before = ctx->device_memory_stats(gpu);
  REQUIRE(before.limit_bytes > 0);
  REQUIRE(before.current_bytes <= before.limit_bytes);

  constexpr std::size_t kBytes = 8u << 20;
  {
    rmm::cuda_set_device_raii const guard{rmm::cuda_device_id{gpu}};
    auto const mr = ffi::device_resource(*ctx, gpu);
    rmm::device_buffer buffer(kBytes, cudf::get_default_stream(), mr);
    REQUIRE(buffer.data() != nullptr);
    auto const during = ctx->device_memory_stats(gpu);
    REQUIRE(during.current_bytes >= before.current_bytes + kBytes);
    REQUIRE(during.peak_bytes >= during.current_bytes);
    REQUIRE(ctx->leak_report().device_bytes >= kBytes);
  }
  REQUIRE(ctx->device_memory_stats(gpu).current_bytes == before.current_bytes);
  REQUIRE(ctx->device_memory_stats(gpu).peak_bytes >= before.current_bytes + kBytes);

  auto const host = ctx->host_memory_stats();
  REQUIRE(host.limit_bytes > 0);
  REQUIRE(host.current_bytes <= host.limit_bytes);

  // No allocator: its counters stay zero.
  REQUIRE(ctx->host_allocator_stats().total_allocations == 0);

  REQUIRE(category_of([&] { (void)ctx->device_memory_stats(1000); }) ==
          ffi::ErrorCategory::kInvalidArgument);
  REQUIRE(category_of([&] { (void)ctx->device_resource_addr(-1); }) ==
          ffi::ErrorCategory::kInvalidArgument);
}

// ---------------------------------------------------------------------------
// 2 + 3. Prepared fragments; binary Substrait
// ---------------------------------------------------------------------------

TEST_CASE("FFI prepared fragment runs many times with independent inputs and results",
          "[isolated_context][sirius_ffi][ffi_queryaccel]")
{
  auto ctx = make_context();
  arrow_source source;

  auto const check = [&](bool json) {
    auto prepared = ffi::make_prepared_fragment(*ctx);
    prepared->declare_input_column(0, "a", "BIGINT");
    REQUIRE_THROWS_AS(prepared->new_run(), std::logic_error);
    auto const plan = aggregate_plan(stream_read(0));
    if (json) {
      prepared->prepare_json(to_json(plan));
    } else {
      prepared->prepare(plan);
    }
    REQUIRE_THROWS(prepared->prepare(plan));
    REQUIRE_THROWS(prepared->declare_input_column(0, "b", "BIGINT"));
    INFO("replans per run: " << prepared->replans());
    REQUIRE(*prepared->output_names() ==
            std::vector<std::string>{"count_a", "sum_a", "min_a", "max_a"});
    REQUIRE(prepared->output_types()->size() == 4);

    // Sequential re-runs, each with its own input.
    for (std::int64_t i = 0; i < 3; ++i) {
      auto run = prepared->new_run();
      push_range(*run, source, 100 * i, 100 * i + 1000 + i);
      run->run();
      REQUIRE(aggregate_row(*run) == aggregate_of(100 * i, 100 * i + 1000 + i));
    }

    // Two run states alive at once: bindings and results stay separate, whatever the order of
    // pushing, running and draining.
    auto first  = prepared->new_run();
    auto second = prepared->new_run();
    push_range(*second, source, 5000, 7000);
    push_range(*first, source, 0, 10);
    second->run();
    first->run();
    REQUIRE(aggregate_row(*first) == aggregate_of(0, 10));
    REQUIRE(aggregate_row(*second) == aggregate_of(5000, 7000));

    // An abandoned run (built, fed, never run) does not disturb later ones.
    {
      auto abandoned = prepared->new_run();
      push_range(*abandoned, source, 0, 3);
    }
    auto last = prepared->new_run();
    push_range(*last, source, 7, 8);
    last->run();
    REQUIRE(aggregate_row(*last) == aggregate_of(7, 8));
    REQUIRE(prepared->run_count() == 7);
    return prepared->replans();
  };

  SECTION("binary plan") { check(false); }
  SECTION("JSON plan") { check(true); }
  SECTION("forced re-lowering per run")
  {
    ::setenv("SIRIUS_FFI_PREPARED_REPLAN", "1", 1);
    bool const replans = check(false);
    ::unsetenv("SIRIUS_FFI_PREPARED_REPLAN");
    REQUIRE(replans);
  }
}

TEST_CASE("FFI prepared fragment over a parquet file re-reads it on every run",
          "[isolated_context][sirius_ffi][ffi_queryaccel]")
{
  sirius::test::scratch_dir scratch("ffi_qa_prepared_parquet");
  auto const path = scratch.file("rows.parquet");
  write_parquet(path);

  auto ctx      = make_context();
  auto prepared = ffi::make_prepared_fragment(*ctx);
  prepared->prepare(aggregate_plan(file_read(path)));
  INFO("replans per run: " << prepared->replans());
  for (int i = 0; i < 3; ++i) {
    auto run = prepared->new_run();
    REQUIRE(*run->result_names() == *prepared->output_names());
    run->run();
    REQUIRE(aggregate_row(*run) == aggregate_of(0, kRows));
  }

  // A plan that fails to plan fails in prepare(), and prepare() may be retried.
  auto broken = ffi::make_prepared_fragment(*ctx);
  REQUIRE(category_of([&] { broken->prepare_json("{ not json"); }) ==
          ffi::ErrorCategory::kInvalidArgument);
  REQUIRE_THROWS(broken->prepare(scan_plan(file_read(scratch.file("missing.parquet")))));
  broken->prepare(scan_plan(file_read(path)));
  auto run = broken->new_run();
  run->run();
  REQUIRE(sorted_result(*run) == iota(0, kRows));
}

TEST_CASE("FFI binary Substrait is accepted by execute, build and prepare",
          "[isolated_context][sirius_ffi][ffi_queryaccel]")
{
  sirius::test::scratch_dir scratch("ffi_qa_binary");
  auto const path = scratch.file("rows.parquet");
  write_parquet(path, 5000);

  auto ctx = make_context();
  arrow_source source;

  // Context::execute_substrait (binary) and its JSON twin agree.
  ArrowArrayStream binary{};
  ctx->execute_substrait(scan_plan(file_read(path)), reinterpret_cast<std::uintptr_t>(&binary));
  ArrowArrayStream json{};
  ctx->execute_substrait_json(to_json(scan_plan(file_read(path))),
                              reinterpret_cast<std::uintptr_t>(&json));
  REQUIRE(sorted_first_column(binary) == iota(0, 5000));
  REQUIRE(sorted_first_column(json) == iota(0, 5000));

  // Fragment::build (binary) over a declared input stream.
  auto fragment = ffi::make_fragment(*ctx);
  fragment->declare_input_column(0, "a", "BIGINT");
  fragment->build(scan_plan(stream_read(0)));
  push_range(*fragment, source, 10, 20);
  fragment->run();
  REQUIRE(sorted_result(*fragment) == iota(10, 20));

  // Bytes that are not a Substrait plan are an argument error, not a crash.
  auto bad = ffi::make_fragment(*ctx);
  REQUIRE_THROWS(bad->build(std::string("\xff\xff not a plan")));
}

// ---------------------------------------------------------------------------
// 4. Device-side results and inputs
// ---------------------------------------------------------------------------

TEST_CASE("FFI device-side result stays on the GPU and feeds another fragment",
          "[isolated_context][sirius_ffi][ffi_queryaccel]")
{
  sirius::test::scratch_dir scratch("ffi_qa_device");
  auto const path = scratch.file("rows.parquet");
  write_parquet(path);

  auto ctx      = make_context();
  int const gpu = ctx->active_gpu_ids()->front();

  // A fragment with one output stream is the device-side twin of a result fragment.
  auto const scan_to_device = [&] {
    auto producer = ffi::make_fragment(*ctx);
    producer->declare_output(7);
    producer->build(scan_plan(file_read(path)));
    REQUIRE_THROWS(producer->pull_device(7));  // before run()
    producer->run();
    REQUIRE(*producer->output_types() == std::vector<std::string>{"BIGINT"});
    auto batches = pull_all(*producer, 7);
    REQUIRE_FALSE(batches.empty());
    REQUIRE(producer->pull_device(7) == nullptr);
    return batches;
  };

  SECTION("table views and Arrow device arrays expose the device buffers")
  {
    auto batches = scan_to_device();
    REQUIRE(ctx->leak_report().live_device_batches == batches.size());
    std::vector<std::int64_t> from_views;
    std::vector<std::int64_t> from_arrow;
    for (auto const& batch : batches) {
      REQUIRE(batch->gpu_id() == gpu);
      REQUIRE(batch->num_columns() == 1);
      REQUIRE(batch->size_bytes() >= batch->num_rows() * 8);
      auto const values = device_column(*batch);
      from_views.insert(from_views.end(), values.begin(), values.end());

      ArrowDeviceArray array{};
      ArrowSchema schema{};
      batch->export_arrow_device(
        reinterpret_cast<std::uintptr_t>(&array), reinterpret_cast<std::uintptr_t>(&schema), {"a"});
      REQUIRE(array.device_type == ARROW_DEVICE_CUDA);
      REQUIRE(array.device_id == gpu);
      REQUIRE(array.array.length == static_cast<std::int64_t>(batch->num_rows()));
      REQUIRE(array.array.n_children == 1);
      REQUIRE(std::string(schema.format) == "+s");
      REQUIRE(std::string(schema.children[0]->format) == "l");
      REQUIRE(std::string(schema.children[0]->name) == "a");
      auto const* column = array.array.children[0];
      // Zero-copy: the Arrow data buffer is the cuDF column's buffer.
      REQUIRE(column->buffers[1] ==
              static_cast<const void*>(ffi::table_view(*batch).column(0).data<std::int64_t>()));
      {
        rmm::cuda_set_device_raii const guard{rmm::cuda_device_id{gpu}};
        auto const exported = device_i64s(
          static_cast<const std::int64_t*>(column->buffers[1]) + column->offset, column->length);
        from_arrow.insert(from_arrow.end(), exported.begin(), exported.end());
      }
      schema.release(&schema);
      // The array keeps the data alive without the handle...
      REQUIRE(ctx->leak_report().live_device_batches == batches.size());
      array.array.release(&array.array);
      REQUIRE(array.array.release == nullptr);
    }
    std::sort(from_views.begin(), from_views.end());
    std::sort(from_arrow.begin(), from_arrow.end());
    REQUIRE(from_views == iota(0, kRows));
    REQUIRE(from_arrow == iota(0, kRows));
    batches.clear();
    REQUIRE(ctx->leak_report().live_device_batches == 0);
  }

  SECTION("push_device hands the batches to another fragment without a host round trip")
  {
    auto batches  = scan_to_device();
    auto consumer = ffi::make_fragment(*ctx);
    consumer->declare_input_column(0, "a", "BIGINT");
    consumer->build(aggregate_plan(stream_read(0)));
    for (auto& batch : batches) {
      consumer->push_device(0, *batch);
      REQUIRE(batch->empty());
      REQUIRE_THROWS_AS(batch->num_rows(), std::logic_error);
      REQUIRE_THROWS_AS(consumer->push_device(0, *batch), std::logic_error);
    }
    consumer->close_input(0, 0);
    consumer->run();
    REQUIRE(aggregate_row(*consumer) == aggregate_of(0, kRows));
  }

  SECTION("push_device rejects a batch while an Arrow export of it is alive, and bad targets")
  {
    auto batches = scan_to_device();
    auto& batch  = *batches.front();
    ArrowDeviceArray array{};
    batch.export_arrow_device(reinterpret_cast<std::uintptr_t>(&array), 0);

    auto consumer = ffi::make_fragment(*ctx);
    consumer->declare_input_column(0, "a", "BIGINT");
    REQUIRE_THROWS_AS(consumer->push_device(0, batch), std::logic_error);  // before build
    consumer->build(scan_plan(stream_read(0)));
    REQUIRE_THROWS_AS(consumer->push_device(0, batch), std::logic_error);  // export alive
    REQUIRE_FALSE(batch.empty());
    array.array.release(&array.array);
    REQUIRE(category_of([&] { consumer->push_device(9, batch); }) ==
            ffi::ErrorCategory::kInvalidArgument);  // undeclared stream

    // A type mismatch leaves the handle intact.
    auto strings = ffi::make_fragment(*ctx);
    strings->declare_input_column(0, "a", "VARCHAR");
    substrait::Rel read = stream_read(0);
    read.mutable_read()
      ->mutable_base_schema()
      ->mutable_struct_()
      ->mutable_types(0)
      ->mutable_string()
      ->set_nullability(kNullable);
    strings->build(scan_plan(read));
    REQUIRE(category_of([&] { strings->push_device(0, batch); }) ==
            ffi::ErrorCategory::kInvalidArgument);
    REQUIRE_FALSE(batch.empty());

    auto const rows = batch.num_rows();
    consumer->push_device(0, batch);
    consumer->close_input(0, 0);
    consumer->run();
    REQUIRE(sorted_result(*consumer).size() == rows);
  }

  SECTION("push_arrow_device imports an Arrow device array in place")
  {
    auto batches  = scan_to_device();
    auto consumer = ffi::make_fragment(*ctx);
    consumer->declare_input_column(0, "a", "BIGINT");
    consumer->build(aggregate_plan(stream_read(0)));
    for (auto& batch : batches) {
      ArrowDeviceArray array{};
      ArrowSchema schema{};
      batch->export_arrow_device(reinterpret_cast<std::uintptr_t>(&array),
                                 reinterpret_cast<std::uintptr_t>(&schema));
      // The array alone keeps the data alive.
      batch.reset();
      consumer->push_arrow_device(
        0, reinterpret_cast<std::uintptr_t>(&array), reinterpret_cast<std::uintptr_t>(&schema));
      REQUIRE(array.array.release == nullptr);  // taken over
      schema.release(&schema);
    }
    consumer->close_input(0, 0);
    consumer->run();
    REQUIRE(aggregate_row(*consumer) == aggregate_of(0, kRows));
    consumer.reset();
    REQUIRE(ctx->leak_report().live_device_batches == 0);

    // Bad calls: null addresses, and an array that is not on a CUDA device (taken over anyway).
    auto other = ffi::make_fragment(*ctx);
    other->declare_input_column(0, "a", "BIGINT");
    other->build(scan_plan(stream_read(0)));
    REQUIRE(category_of([&] { other->push_arrow_device(0, 0, 0); }) ==
            ffi::ErrorCategory::kInvalidArgument);
  }

  SECTION("an embedder-built cudf table from the device resource is a fragment input")
  {
    constexpr cudf::size_type kBuilt = 1000;
    std::unique_ptr<ffi::DeviceBatch> built;
    auto const before = ctx->device_memory_stats(gpu).current_bytes;
    {
      rmm::cuda_set_device_raii const guard{rmm::cuda_device_id{gpu}};
      auto const stream = cudf::get_default_stream();
      auto const mr     = ffi::device_resource(*ctx, gpu);
      auto const init   = cudf::make_fixed_width_scalar<std::int64_t>(100, stream, mr);
      std::vector<std::unique_ptr<cudf::column>> columns;
      columns.push_back(cudf::sequence(kBuilt, *init, stream, mr));
      built = ffi::make_device_batch(*ctx, cudf::table(std::move(columns)), gpu);
    }
    REQUIRE(built->num_rows() == kBuilt);
    REQUIRE(ctx->device_memory_stats(gpu).current_bytes >= before + kBuilt * 8);
    REQUIRE(device_column(*built) == iota(100, 100 + kBuilt));

    auto consumer = ffi::make_fragment(*ctx);
    consumer->declare_input_column(0, "a", "BIGINT");
    consumer->build(aggregate_plan(stream_read(0)));
    consumer->push_device(0, *built);
    consumer->close_input(0, 0);
    consumer->run();
    REQUIRE(aggregate_row(*consumer) == aggregate_of(100, 100 + kBuilt));
  }
}

// ---------------------------------------------------------------------------
// 5. Parquet row-group selection
// ---------------------------------------------------------------------------

TEST_CASE("FFI parquet row-group selection reads only the listed row groups",
          "[isolated_context][sirius_ffi][ffi_queryaccel]")
{
  sirius::test::scratch_dir scratch("ffi_qa_row_groups");
  auto const path  = scratch.file("rows.parquet");
  auto const other = scratch.file("other.parquet");
  write_parquet(path);
  write_parquet(other);
  auto const sizes = row_group_sizes(path);
  REQUIRE(sizes.size() >= 4);

  // Rows of row group `g` (the file holds 0..kRows-1 in order).
  auto const rows_of = [&](std::vector<int> const& groups) {
    std::vector<std::int64_t> starts(sizes.size() + 1, 0);
    std::partial_sum(sizes.begin(), sizes.end(), starts.begin() + 1);
    std::vector<std::int64_t> rows;
    for (int g : groups) {
      auto const part =
        iota(starts[static_cast<std::size_t>(g)], starts[static_cast<std::size_t>(g) + 1]);
      rows.insert(rows.end(), part.begin(), part.end());
    }
    std::sort(rows.begin(), rows.end());
    return rows;
  };

  auto ctx          = make_context();
  auto const select = [&](std::vector<std::int32_t> const& groups, std::string const& declared) {
    auto fragment = ffi::make_fragment(*ctx);
    fragment->declare_parquet_row_groups(declared, groups);
    fragment->build(scan_plan(file_read(path)));
    fragment->run();
    return sorted_result(*fragment);
  };

  REQUIRE(select({1, 3}, path) == rows_of({1, 3}));
  // Unordered and repeated ordinals, declared through a file: URI.
  REQUIRE(select({3, 0, 3}, "file://" + path) == rows_of({0, 3}));
  REQUIRE(select({static_cast<std::int32_t>(sizes.size()) - 1}, path) ==
          rows_of({static_cast<int>(sizes.size()) - 1}));
  // An empty selection reads nothing; no selection reads everything.
  REQUIRE(select({}, path).empty());
  {
    auto whole = ffi::make_fragment(*ctx);
    whole->build(scan_plan(file_read(path)));
    whole->run();
    REQUIRE(sorted_result(*whole) == iota(0, kRows));
  }

  // The selection applies to every scan of the file: an aggregate over it sees only those rows.
  {
    auto fragment = ffi::make_fragment(*ctx);
    fragment->declare_parquet_row_groups(path, {2});
    fragment->build(aggregate_plan(file_read(path)));
    fragment->run();
    auto const rows = rows_of({2});
    REQUIRE(aggregate_row(*fragment) == aggregate_of(rows.front(), rows.back() + 1));
  }

  // A prepared fragment keeps its selection across runs.
  {
    auto prepared = ffi::make_prepared_fragment(*ctx);
    prepared->declare_parquet_row_groups(path, {0, 2});
    prepared->prepare(scan_plan(file_read(path)));
    for (int i = 0; i < 2; ++i) {
      auto run = prepared->new_run();
      run->run();
      REQUIRE(sorted_result(*run) == rows_of({0, 2}));
    }
  }

  // Errors: an ordinal past the file's row groups, a selection for a file the plan does not
  // read, a negative ordinal, and a declaration after build().
  {
    auto fragment = ffi::make_fragment(*ctx);
    fragment->declare_parquet_row_groups(path, {static_cast<std::int32_t>(sizes.size())});
    REQUIRE(category_of([&] {
              fragment->build(scan_plan(file_read(path)));
              fragment->run();
            }) == ffi::ErrorCategory::kInvalidArgument);
  }
  {
    auto fragment = ffi::make_fragment(*ctx);
    fragment->declare_parquet_row_groups(other, {0});
    REQUIRE(category_of([&] { fragment->build(scan_plan(file_read(path))); }) ==
            ffi::ErrorCategory::kInvalidArgument);
    // The failed build left no selection behind for the next plan on this Context.
    auto next = ffi::make_fragment(*ctx);
    next->build(scan_plan(file_read(path)));
    next->run();
    REQUIRE(sorted_result(*next) == iota(0, kRows));
  }
  {
    auto fragment = ffi::make_fragment(*ctx);
    REQUIRE_THROWS_AS(fragment->declare_parquet_row_groups(path, {-1}), std::invalid_argument);
    REQUIRE_THROWS_AS(fragment->declare_parquet_row_groups("", {0}), std::invalid_argument);
    fragment->build(scan_plan(file_read(path)));
    REQUIRE_THROWS(fragment->declare_parquet_row_groups(path, {0}));
  }
}

// ---------------------------------------------------------------------------
// 6. Error classification
// ---------------------------------------------------------------------------

TEST_CASE("FFI failures classify into stable categories",
          "[isolated_context][sirius_ffi][ffi_queryaccel]")
{
  sirius::test::scratch_dir scratch("ffi_qa_errors");
  auto const path = scratch.file("rows.parquet");
  write_parquet(path, 5000);

  REQUIRE(ffi::classify_current_exception() == ffi::ErrorCategory::kInternal);  // no exception
  REQUIRE(std::string(ffi::error_category_name(ffi::ErrorCategory::kDeviceOutOfMemory)) ==
          "device_out_of_memory");
  REQUIRE(std::string(ffi::error_category_name(ffi::ErrorCategory::kCancelled)) == "cancelled");

  auto ctx      = make_context();
  int const gpu = ctx->active_gpu_ids()->front();
  ArrowArrayStream out{};
  auto const addr = reinterpret_cast<std::uintptr_t>(&out);

  // Invalid argument: malformed JSON, a call in the wrong state, an unreadable file.
  REQUIRE(category_of([&] { ctx->execute_substrait_json("{ nope", addr); }) ==
          ffi::ErrorCategory::kInvalidArgument);
  {
    auto fragment = ffi::make_fragment(*ctx);
    REQUIRE(category_of([&] { fragment->run(); }) == ffi::ErrorCategory::kInvalidArgument);
    REQUIRE(category_of([&] { fragment->push_arrow(0, 0, 0); }) ==
            ffi::ErrorCategory::kInvalidArgument);
  }
  REQUIRE(category_of([&] {
            ctx->execute_substrait(scan_plan(file_read(scratch.file("missing.parquet"))), addr);
          }) == ffi::ErrorCategory::kInvalidArgument);

  // Device out of memory: more than the GPU's configured limit from the engine's resource.
  {
    rmm::cuda_set_device_raii const guard{rmm::cuda_device_id{gpu}};
    auto const mr    = ffi::device_resource(*ctx, gpu);
    auto const limit = ctx->device_memory_stats(gpu).limit_bytes;
    REQUIRE(category_of([&] {
              rmm::device_buffer too_big(limit + (64u << 20), cudf::get_default_stream(), mr);
            }) == ffi::ErrorCategory::kDeviceOutOfMemory);
  }

  // Foreign exceptions.
  REQUIRE(category_of([] { throw std::bad_alloc(); }) == ffi::ErrorCategory::kHostOutOfMemory);
  REQUIRE(category_of([] { throw 42; }) == ffi::ErrorCategory::kInternal);
  REQUIRE(category_of([] { throw std::runtime_error("something else"); }) ==
          ffi::ErrorCategory::kInternal);
  REQUIRE(category_of([] {
            throw std::runtime_error("CUDA error at: x.cpp:1: cudaErrorIllegalAddress");
          }) == ffi::ErrorCategory::kDeviceError);

  // The Context is still usable.
  ctx->execute_substrait(scan_plan(file_read(path)), addr);
  REQUIRE(sorted_first_column(out) == iota(0, 5000));
}

// ---------------------------------------------------------------------------
// 7. Cache and memory control, leak report, cancellation
// ---------------------------------------------------------------------------

TEST_CASE("FFI clear_caches, trim_device_pools and leak_report",
          "[isolated_context][sirius_ffi][ffi_queryaccel]")
{
  sirius::test::scratch_dir scratch("ffi_qa_caches");
  auto const path = scratch.file("rows.parquet");
  write_parquet(path);

  auto ctx = make_context();
  // A fresh engine holds no device memory; its standing host structures are the baseline.
  REQUIRE(ctx->leak_report().clean());
  REQUIRE(ctx->leak_report().host_bytes == ctx->leak_report().host_baseline_bytes);
  auto const run_it = [&] {
    auto fragment = ffi::make_fragment(*ctx);
    fragment->build(aggregate_plan(file_read(path)));
    REQUIRE(ctx->leak_report().live_fragments == 1);
    fragment->run();
    return aggregate_row(*fragment);
  };

  REQUIRE(run_it() == aggregate_of(0, kRows));
  ctx->clear_caches();
  // Cleared caches are rebuilt on demand.
  REQUIRE(run_it() == aggregate_of(0, kRows));
  ctx->clear_caches();
  ctx->clear_caches();

  // Trimming releases only unused pool memory: a second trim has nothing left to release.
  (void)ctx->trim_device_pools();
  REQUIRE(ctx->trim_device_pools() == 0);
  REQUIRE(run_it() == aggregate_of(0, kRows));

  // With caches cleared and nothing held, nothing is outstanding.
  ctx->clear_caches();
  auto const report = ctx->leak_report();
  INFO(report.text);
  REQUIRE(report.live_fragments == 0);
  REQUIRE(report.live_device_batches == 0);
  REQUIRE(report.live_export_bytes == 0);
  REQUIRE(report.device_bytes == 0);
  // Host pools: the standing structures, plus at most a few retained small-buffer slabs.
  REQUIRE(report.host_bytes >= report.host_baseline_bytes);
  REQUIRE(report.host_bytes - report.host_baseline_bytes <= (64u << 20));
  REQUIRE(report.clean());
  REQUIRE(report.text.find("gpu ") != std::string::npos);

  // Something held shows up, and goes away with it.
  {
    auto producer = ffi::make_fragment(*ctx);
    producer->declare_output(1);
    producer->build(scan_plan(file_read(path)));
    producer->run();
    auto batches = pull_all(*producer, 1);
    producer.reset();
    auto const holding = ctx->leak_report();
    REQUIRE_FALSE(holding.clean());
    REQUIRE(holding.live_fragments == 0);
    REQUIRE(holding.live_device_batches == batches.size());
    REQUIRE(holding.device_bytes >= static_cast<std::uint64_t>(kRows) * 8);
  }
  ctx->clear_caches();
  INFO(ctx->leak_report().text);
  REQUIRE(ctx->leak_report().clean());
}

TEST_CASE("FFI cancel interrupts the execution in progress and leaves the Context usable",
          "[isolated_context][sirius_ffi][ffi_queryaccel]")
{
  sirius::test::scratch_dir scratch("ffi_qa_cancel");
  auto const path = scratch.file("rows.parquet");
  write_parquet(path);

  auto ctx = make_context();
  ArrowArrayStream out{};
  auto const addr = reinterpret_cast<std::uintptr_t>(&out);

  // A cancel that arrives while nothing runs is dropped when the next execution begins.
  ctx->cancel();
  ctx->execute_substrait(scan_plan(file_read(path)), addr);
  REQUIRE(sorted_first_column(out) == iota(0, kRows));

  // The capture-pause hook runs inside the execution, after it began and before the plan is
  // lowered: a cancel there is seen by this execution.
  ffi::testing::set_capture_pause_hook([&] { ctx->cancel(); });
  auto const category =
    category_of([&] { ctx->execute_substrait(scan_plan(file_read(path)), addr); });
  ffi::testing::set_capture_pause_hook({});
  REQUIRE(category == ffi::ErrorCategory::kCancelled);
  REQUIRE(out.release == nullptr);

  // The next execution is not affected.
  ctx->execute_substrait(scan_plan(file_read(path)), addr);
  REQUIRE(sorted_first_column(out) == iota(0, kRows));
}
