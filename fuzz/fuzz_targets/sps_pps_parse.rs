#![no_main]
#![forbid(unsafe_code)]

use h264r_common::params::{Pps, Sps};
use libfuzzer_sys::fuzz_target;

fuzz_target!(|data: &[u8]| {
    let _ = Sps::parse(data);
    let _ = Pps::parse(data, None);

    if let Some((&split_byte, body)) = data.split_first() {
        let split = usize::from(split_byte).min(body.len());
        let (sps_rbsp, pps_rbsp) = body.split_at(split);
        if let Ok(sps) = Sps::parse(sps_rbsp) {
            let _ = Pps::parse(pps_rbsp, Some(&sps));
        }
    }
});
