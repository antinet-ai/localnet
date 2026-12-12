//! Optimized decode launches carry measured nvcc 13.0 resources; later compilers keep their own selected measurements.
const std = @import("std");
const registry = @import("core").contract.registry;
