#![no_main]
#![forbid(unsafe_code)]

use h264r_common::nal::NalUnit;
use h264r_common::nal::annexb::{split_annexb, split_length_prefixed};
use h264r_common::nal::avcc::AvccConfig;
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    for raw_nal in split_annexb(data) {
        let _ = NalUnit::parse(raw_nal);
    }
    if let Ok(nals) = split_length_prefixed(data, 4) {
        for raw_nal in nals {
            let _ = NalUnit::parse(raw_nal);
        }
    }
    let _ = AvccConfig::parse(data);
    let _ = NalUnit::parse(data);
});
