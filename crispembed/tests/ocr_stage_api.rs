// Model-free contract for the OCR stage mirror and load-time licence
// acceptance. Links the native library like every other integration test;
// writes only tiny metadata-only GGUFs and a PNM image to a temp directory.

use crispembed::*;
use std::mem::{offset_of, size_of};
use std::path::{Path, PathBuf};

// ── Layout: the Rust mirror is the native struct, field by field ────────────

#[test]
fn ocr_stage_mirror_matches_native_layout() {
    use crispembed_sys::CrispembedOcrStage as S;
    let mut native = [0usize; 22];
    let size = unsafe { crispembed_sys::crispembed_ocr_stage_abi(native.as_mut_ptr(), 22) };
    assert_eq!(size, size_of::<S>(), "sizeof(crispembed_ocr_stage)");
    let mirror = [
        offset_of!(S, source_type),
        offset_of!(S, engine),
        offset_of!(S, model_a),
        offset_of!(S, model_b),
        offset_of!(S, model_c),
        offset_of!(S, cleanup_enabled),
        offset_of!(S, denoise),
        offset_of!(S, cleanup),
        offset_of!(S, det_prob_threshold),
        offset_of!(S, det_box_threshold),
        offset_of!(S, det_target_short),
        offset_of!(S, det_max_side),
        offset_of!(S, det_min_height),
        offset_of!(S, det_width_height_ratio),
        offset_of!(S, det_max_candidates),
        offset_of!(S, det_dilation),
        offset_of!(S, det_score_mode),
        offset_of!(S, vlm_max_tokens),
        offset_of!(S, vlm_prompt),
        offset_of!(S, min_chars),
        offset_of!(S, min_confidence),
        offset_of!(S, page_segmentation),
    ];
    assert_eq!(mirror, native, "member offsets in declaration order");
}

#[test]
fn engine_selectors_cover_every_native_id() {
    let ids = [
        OCR_ENGINE_DBNET_TROCR,
        OCR_ENGINE_SURYA,
        OCR_ENGINE_GOT,
        OCR_ENGINE_GLM,
        OCR_ENGINE_QWEN2VL,
        OCR_ENGINE_INTERNVL2,
        OCR_ENGINE_TESSERACT,
        OCR_ENGINE_PARSEQ,
        OCR_ENGINE_DEEPSEEK_OCR2,
        OCR_ENGINE_PIX2STRUCT,
        OCR_ENGINE_GRANITE_VISION,
        OCR_ENGINE_LIGHTONOCR,
        OCR_ENGINE_QWEN3VL,
        OCR_ENGINE_UNLIMITED_OCR,
        OCR_ENGINE_UNIFIED,
        OCR_ENGINE_TESSERACT_FRAKTUR,
        OCR_ENGINE_PPOCRV6,
        OCR_ENGINE_EASYOCR,
        OCR_ENGINE_OLMOCR,
        OCR_ENGINE_LFM2_VL,
        OCR_ENGINE_QWEN35_OCR,
        OCR_ENGINE_OVISOCR2,
        OCR_ENGINE_OVISOCR3,
        OCR_ENGINE_MINICPM_OCR,
        OCR_ENGINE_TELEOCR,
        OCR_ENGINE_MINERU25_PRO,
        OCR_ENGINE_OXR,
        OCR_ENGINE_LECTOR,
        OCR_ENGINE_WARAQA,
        OCR_ENGINE_HEOCR,
        OCR_ENGINE_PYLAIA,
        OCR_ENGINE_MUHARAF,
        OCR_ENGINE_HEOCR_CRNN,
        OCR_ENGINE_EYNOLLAH,
    ];
    for (expected, id) in ids.iter().enumerate() {
        assert_eq!(*id, expected as i32);
    }
    assert_eq!(OCR_ENGINE_COUNT as usize, ids.len());
}

#[test]
#[allow(deprecated)]
fn deprecated_math_ocr_alias_is_the_ocr_model() {
    fn same<T>(_: Option<T>, _: Option<T>) {}
    same::<OcrModel>(None, None::<MathOcr>);
}

// ── Defaults equal the native ones; every field reaches the C struct ────────

#[test]
fn cleanup_defaults_equal_native_defaults() {
    let ours = OcrCleanupSpec::default().to_native();
    let native = unsafe { crispembed_sys::crispembed_scan_cleanup_defaults() };
    assert_eq!(ours.deskew, native.deskew);
    assert_eq!(ours.crop_borders, native.crop_borders);
    assert_eq!(ours.whiten_background, native.whiten_background);
    assert_eq!(ours.binarize, native.binarize);
    assert_eq!(ours.binarize_method, native.binarize_method);
    assert_eq!(ours.sauvola_k, native.sauvola_k);
    assert_eq!(ours.sauvola_window, native.sauvola_window);
    assert_eq!(ours.morph_kernel, native.morph_kernel);
    assert_eq!(ours.border_threshold, native.border_threshold);
    assert_eq!(ours.deskew_max_angle, native.deskew_max_angle);
    assert_eq!(ours.despeckle, native.despeckle);
    assert_eq!(ours.despeckle_thresh, native.despeckle_thresh);
    assert_eq!(ours.blackfilter, native.blackfilter);
    assert_eq!(ours.blackfilter_thresh, native.blackfilter_thresh);
    assert_eq!(ours.deskew_consensus, native.deskew_consensus);

    assert_eq!(OcrCleanupSpec::default().deskew_consensus, DeskewConsensus::Consensus);
}

#[test]
fn deskew_consensus_carries_every_native_mode() {
    for (mode, native) in [
        (DeskewConsensus::Off, 0),
        (DeskewConsensus::Consensus, 1),
        (DeskewConsensus::RectifyRuled, 2),
    ] {
        let spec = OcrCleanupSpec { deskew_consensus: mode, ..Default::default() };
        assert_eq!(spec.to_native().deskew_consensus, native);
        assert_eq!(i32::from(mode), native);
        assert_eq!(DeskewConsensus::from(native), mode);
    }
    // Bool-era callers: `true`/`false` convert to modes 1/0.
    assert_eq!(DeskewConsensus::from(true), DeskewConsensus::Consensus);
    assert_eq!(DeskewConsensus::from(false), DeskewConsensus::Off);
    let legacy = OcrCleanupSpec { deskew_consensus: true.into(), ..Default::default() };
    assert_eq!(legacy.to_native().deskew_consensus, 1);
    assert!(bool::from(DeskewConsensus::RectifyRuled));
    assert!(!bool::from(DeskewConsensus::Off));
    assert_eq!(OcrCleanupSpec::default().with_deskew_consensus(2).to_native().deskew_consensus, 2);
    assert_eq!(OcrCleanupSpec::default().with_deskew_consensus(false).to_native().deskew_consensus, 0);

    // Mode 2 reaches the native stage struct that the pipeline consumes.
    let stage = OcrStageSpec {
        cleanup: OcrCleanupSpec::default().with_deskew_consensus(DeskewConsensus::RectifyRuled),
        ..Default::default()
    };
    let mut keep = Vec::new();
    let native = stage.to_native(&mut keep).expect("stage marshals");
    assert_eq!(native.cleanup.deskew_consensus, 2);
}

fn c_str(ptr: *const std::os::raw::c_char) -> Option<String> {
    (!ptr.is_null()).then(|| unsafe { std::ffi::CStr::from_ptr(ptr) }.to_string_lossy().into_owned())
}

#[test]
fn stage_spec_marshals_every_field() {
    let spec = OcrStageSpec {
        source_type: 2,
        engine: OCR_ENGINE_PPOCRV6,
        model_a: "det.gguf".into(),
        model_b: "rec.gguf".into(),
        model_c: "pp-lcnet.gguf".into(),
        cleanup: OcrCleanupSpec { enabled: false, denoise: true, despeckle: false, ..Default::default() },
        det_prob_threshold: 0.25,
        det_box_threshold: 0.6,
        det_target_short: 960,
        det_max_side: 1800,
        det_min_height: 12,
        det_width_height_ratio: -1.0,
        det_max_candidates: 500,
        det_dilation: -1,
        det_score_mode: 1,
        vlm_max_tokens: 64,
        vlm_prompt: "transcribe".into(),
        min_chars: 3,
        min_confidence: 0.4,
        page_segmentation: 1,
    };
    let mut keep = Vec::new();
    let c = spec.to_native(&mut keep).unwrap();
    assert_eq!((c.source_type, c.engine), (2, OCR_ENGINE_PPOCRV6));
    assert_eq!(c_str(c.model_a).as_deref(), Some("det.gguf"));
    assert_eq!(c_str(c.model_b).as_deref(), Some("rec.gguf"));
    assert_eq!(c_str(c.model_c).as_deref(), Some("pp-lcnet.gguf"));
    assert_eq!((c.cleanup_enabled, c.denoise, c.cleanup.despeckle), (0, 1, 0));
    assert_eq!((c.det_prob_threshold, c.det_box_threshold), (0.25, 0.6));
    assert_eq!((c.det_target_short, c.det_max_side, c.det_min_height), (960, 1800, 12));
    assert_eq!(c.det_width_height_ratio, -1.0);
    assert_eq!((c.det_max_candidates, c.det_dilation, c.det_score_mode), (500, -1, 1));
    assert_eq!(c.vlm_max_tokens, 64);
    assert_eq!(c_str(c.vlm_prompt).as_deref(), Some("transcribe"));
    assert_eq!((c.min_chars, c.min_confidence, c.page_segmentation), (3, 0.4, 1));

    // Defaults: optional strings are NULL, numeric knobs are the native defaults.
    let d = OcrStageSpec::default().to_native(&mut keep).unwrap();
    assert!(d.model_c.is_null() && d.vlm_prompt.is_null());
    assert_eq!((d.det_prob_threshold, d.det_box_threshold), (0.3, 0.5));
    assert_eq!((d.det_max_side, d.det_min_height, d.det_max_candidates, d.det_dilation), (0, 0, 0, 0));
    assert_eq!((d.min_chars, d.min_confidence, d.page_segmentation), (8, 0.5, 0));

    for bad in [-1, OCR_ENGINE_COUNT, 99] {
        let err = OcrStageSpec { engine: bad, ..Default::default() }.to_native(&mut keep).err().expect("rejected");
        assert!(err.contains("unknown OCR stage engine"), "{err}");
    }
    let nul = OcrStageSpec { model_c: "a\0b".into(), ..Default::default() };
    assert!(nul.to_native(&mut keep).err().expect("rejected").starts_with("model_c"));
}

// ── Load-time licence acceptance ────────────────────────────────────────────

const LICENCE_ENVS: [&str; 6] = [
    "CRISPEMBED_ACCEPT_LICENSE",
    "CRISPEMBED_ACCEPT_QWEN_RESEARCH_LICENSE",
    "CRISPEMBED_ACCEPT_TONGYI_QIANWEN_LICENSE",
    "CRISPEMBED_ACCEPT_LFM_LICENSE",
    "CRISPEMBED_ACCEPT_OXR_LICENSE",
    "CRISPEMBED_ACCEPT_CC_BY_NC_LICENSE",
];

// The native gates read the C runtime environment. On Windows the CRT keeps
// its own copy that SetEnvironmentVariableW (std::env) does not update, so
// mirror every change through _putenv_s as well.
#[cfg(windows)]
extern "C" {
    fn _putenv_s(name: *const std::os::raw::c_char, value: *const std::os::raw::c_char) -> i32;
}

fn set_env(name: &str, value: Option<&str>) {
    match value {
        Some(v) => std::env::set_var(name, v),
        None => std::env::remove_var(name),
    }
    #[cfg(windows)]
    {
        let n = std::ffi::CString::new(name).unwrap();
        let v = std::ffi::CString::new(value.unwrap_or("")).unwrap();
        unsafe { _putenv_s(n.as_ptr(), v.as_ptr()) };
    }
}

fn clear_acceptance() {
    for name in LICENCE_ENVS {
        set_env(name, None);
    }
    reset_model_license_acceptance();
}

/// Metadata-only GGUF v3: string (`Ok`) or uint32 (`Err`) values, no tensors.
fn write_gguf(path: &Path, kvs: &[(&str, Result<&str, u32>)]) {
    let mut out = b"GGUF".to_vec();
    out.extend(3u32.to_le_bytes());
    out.extend(0u64.to_le_bytes());
    out.extend((kvs.len() as u64).to_le_bytes());
    for (key, value) in kvs {
        out.extend((key.len() as u64).to_le_bytes());
        out.extend(key.as_bytes());
        match value {
            Ok(s) => {
                out.extend(8u32.to_le_bytes());
                out.extend((s.len() as u64).to_le_bytes());
                out.extend(s.as_bytes());
            }
            Err(u) => {
                out.extend(4u32.to_le_bytes());
                out.extend(u.to_le_bytes());
            }
        }
    }
    while out.len() % 32 != 0 {
        out.push(0);
    }
    std::fs::write(path, out).unwrap();
}

fn scratch() -> PathBuf {
    let dir = std::env::temp_dir().join(format!("crispembed-ocr-stage-api-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

// One test owns the process environment for every licence check, so no other
// test thread observes a half-set acceptance state.
#[test]
fn restricted_engines_refuse_loads_until_the_licence_is_accepted() {
    clear_acceptance();
    set_env("CRISPEMBED_OFFLINE", Some("1"));

    // Consent API.
    for blanket in ["", "all", "*"] {
        assert!(accept_model_license(blanket).is_err(), "blanket '{blanket}' must be refused");
    }
    assert!(!model_license_load_accepted("qwen-research"));
    accept_model_license("qwen-research").unwrap();
    assert!(model_license_load_accepted("qwen-research"));
    assert!(!model_license_load_accepted("oxr"), "consent covers exactly one tag");
    reset_model_license_acceptance();
    assert!(!model_license_load_accepted("qwen-research"));
    set_env("CRISPEMBED_ACCEPT_QWEN_RESEARCH_LICENSE", Some("1"));
    assert!(model_license_load_accepted("qwen-research"), "legacy variable still accepts");
    clear_acceptance();
    // Download acceptance never covers loading (docs/jina-ocr-license-gate.md).
    for value in ["qwen-research", "all", "*"] {
        set_env(LICENCE_ENVS[0], Some(value));
        assert!(!model_license_load_accepted("qwen-research"), "download acceptance '{value}' is not a load ack");
    }
    clear_acceptance();

    // Direct loads: refused with the licence named, then past the gate.
    let dir = scratch();
    set_env("CRISPEMBED_TELEOCR", Some("1"));
    set_env("CRISPEMBED_OXR", Some("1"));
    let cases: [(&str, &str, Vec<(&str, Result<&str, u32>)>); 5] = [
        ("posformer", "cc-by-nc-sa-3.0", vec![("general.architecture", Ok("posformer"))]),
        ("transcoda", "cc-by-nc-4.0", vec![("general.architecture", Ok("transcoda_ocr"))]),
        ("got", "tongyi-qianwen-research", vec![("general.architecture", Ok("got_ocr"))]),
        ("oxr", "oxr", vec![("general.architecture", Ok("oxr"))]),
        (
            "teleocr",
            "qwen-research",
            vec![("general.architecture", Ok("teleocr")), ("teleocr.gguf_version", Err(1))],
        ),
    ];
    for (name, tag, meta) in &cases {
        let path = dir.join(format!("{name}.gguf"));
        write_gguf(&path, meta);
        let path = path.to_str().unwrap();
        clear_acceptance();
        let err = OcrModel::new(path, 1).err().expect("restricted model must not load");
        assert!(err.contains("restricted licence") && err.contains(tag), "{name}: {err}");
        accept_model_license(tag).unwrap();
        // The metadata-only file still cannot load, but not because of its licence.
        if let Err(err) = OcrModel::new(path, 1) {
            assert!(!err.contains("restricted licence"), "{name} after acceptance: {err}");
        }
    }

    // A TeleOCR pipeline stage reports the refusal from run().
    clear_acceptance();
    let image = dir.join("page.ppm");
    let mut ppm = b"P6\n8 8\n255\n".to_vec();
    ppm.extend(std::iter::repeat_n(255u8, 8 * 8 * 3));
    std::fs::write(&image, ppm).unwrap();
    let stage = OcrStageSpec {
        engine: OCR_ENGINE_TELEOCR,
        model_a: dir.join("teleocr.gguf").to_str().unwrap().to_owned(),
        cleanup: OcrCleanupSpec { enabled: false, ..Default::default() },
        min_chars: 1,
        ..Default::default()
    };
    let mut pipeline =
        CrispOcrPipeline::from_stages(false, None, None, None, None, None, None, &[stage], 1).unwrap();
    let image = image.to_str().unwrap();
    let err = pipeline.run(image).err().expect("refused TeleOCR stage must fail the run");
    assert!(err.contains("restricted licence") && err.contains("qwen-research"), "{err}");
    accept_model_license("qwen-research").unwrap();
    if let Err(err) = pipeline.run(image) {
        assert!(!err.contains("restricted licence"), "after acceptance: {err}");
    }

    clear_acceptance();
    for name in ["CRISPEMBED_TELEOCR", "CRISPEMBED_OXR", "CRISPEMBED_OFFLINE"] {
        set_env(name, None);
    }
    let _ = std::fs::remove_dir_all(&dir);
}
