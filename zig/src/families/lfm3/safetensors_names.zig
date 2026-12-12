//! core's safetensors types under the name the LFM3 admission (weights.zig) imports.
const st = @import("core").safetensors;

pub const DType = st.DType;
pub const Entry = st.Entry;
pub const Header = st.Header;
pub const max_rank = st.max_rank;
pub const parseHeaderPrefixes = st.parseHeaderPrefixes;
