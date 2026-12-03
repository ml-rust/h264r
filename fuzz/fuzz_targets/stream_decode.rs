#![no_main]
#![forbid(unsafe_code)]

use h264r::{AvccConfig, Decoder};
use h264r_common::nal::annexb::split_annexb;
use h264r_common::nal::{NalUnit, NalUnitType};
use h264r_common::params::Sps;
use libfuzzer_sys::fuzz_target;

const MAX_FUZZ_MBS: u64 = 4096;

fn sps_exceeds_mb_limit(raw_nal: &[u8]) -> bool {
    let Ok(nal) = NalUnit::parse(raw_nal) else {
        return false;
    };
    if nal.header.nal_unit_type != NalUnitType::Sps {
        return false;
    }
    let Ok(sps) = Sps::parse(&nal.rbsp) else {
        return false;
    };
    u64::from(sps.width_in_mbs).saturating_mul(u64::from(sps.height_in_mbs)) > MAX_FUZZ_MBS
}

fuzz_target!(|data: &[u8]| {
    if !split_annexb(data)
        .into_iter()
        .any(sps_exceeds_mb_limit)
    {
        let mut dec = Decoder::new();
        let _ = dec.send(data);
        dec.flush();
        while dec.receive().is_some() {}
    }

    if data.len() >= 7 {
        let skip_avcc = AvccConfig::parse(data)
            .is_ok_and(|cfg| cfg.sps_nals.iter().any(|s| sps_exceeds_mb_limit(s)));
        if !skip_avcc && let Ok(mut dec) = Decoder::from_avcc(data) {
            let _ = dec.send(data);
            dec.flush();
            while dec.receive().is_some() {}
        }
    }
});
