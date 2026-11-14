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

/*
 * Typed device-side helpers over sirius/ffi.hpp for embedders that already use libcudf and rmm.
 * Header-only: every function forwards to an address-based member of sirius/ffi.hpp, so
 * sirius/ffi.hpp itself stays free of cudf/rmm includes. The embedder must build against the
 * same libcudf/rmm ABI as libsirius.
 */

#pragma once

#include <cudf/table/table.hpp>
#include <cudf/table/table_view.hpp>

#include <rmm/resource_ref.hpp>

#include <sirius/ffi.hpp>

#include <memory>
#include <utility>

namespace sirius::ffi {

/// Sirius's device memory resource of active GPU `gpu_id` (see Context::device_resource_addr).
/// Valid while `context` lives.
[[nodiscard]] inline rmm::device_async_resource_ref device_resource(const Context& context,
                                                                    int gpu_id)
{ return *reinterpret_cast<rmm::device_async_resource_ref*>(context.device_resource_addr(gpu_id)); }

/// Borrowed view of a DeviceBatch's table. Valid while `batch` lives.
[[nodiscard]] inline cudf::table_view table_view(const DeviceBatch& batch)
{ return *reinterpret_cast<const cudf::table_view*>(batch.table_view_addr()); }

/// Wrap `table` (on active GPU `gpu_id`) as a DeviceBatch; see make_device_batch_from_table_addr.
[[nodiscard]] inline std::unique_ptr<DeviceBatch> make_device_batch(Context& context,
                                                                    cudf::table&& table,
                                                                    int gpu_id)
{
  cudf::table moved(std::move(table));
  return make_device_batch_from_table_addr(
    context, reinterpret_cast<std::uintptr_t>(&moved), gpu_id);
}

}  // namespace sirius::ffi
