#![allow(
    non_upper_case_globals,
    non_camel_case_types,
    non_snake_case,
    dead_code,
    improper_ctypes,
    unnecessary_transmutes,
    clippy::useless_transmute,
    clippy::transmute_int_to_bool,
    clippy::missing_safety_doc
)]
#![doc = "Raw FFI bindings to LiteRT 2.x C API. Use the safe `litert` crate for idiomatic Rust."]

include!(concat!(env!("OUT_DIR"), "/bindings.rs"));

#[cfg(all(test, target_arch = "x86_64", target_env = "msvc"))]
mod msvc_abi_tests {
    use super::{LiteRtLayout, LiteRtRankedTensorType};

    #[test]
    fn layout_matches_litert_msvc_abi() {
        assert_eq!(std::mem::offset_of!(LiteRtLayout, _bitfield_1), 0);
        assert_eq!(std::mem::offset_of!(LiteRtLayout, _bitfield_2), 4);
        assert_eq!(std::mem::offset_of!(LiteRtLayout, dimensions), 8);
        assert_eq!(std::mem::offset_of!(LiteRtLayout, strides), 40);
        assert_eq!(std::mem::size_of::<LiteRtLayout>(), 72);

        let mut layout = LiteRtLayout::default();
        layout.set_rank(4);
        layout.set_has_strides(true);
        assert_eq!(layout.rank(), 4);
        assert!(layout.has_strides());
        assert_eq!(std::mem::offset_of!(LiteRtRankedTensorType, layout), 4);
        assert_eq!(std::mem::size_of::<LiteRtRankedTensorType>(), 76);
    }
}
