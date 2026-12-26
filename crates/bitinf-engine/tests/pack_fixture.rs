use std::fs::{self, File};
use std::io::{Seek, SeekFrom, Write};
use std::path::PathBuf;
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

use bitinf_engine::pack_model::{PackError, PackFileId, PackModel};

struct TempFixture {
    root: PathBuf,
}

impl Drop for TempFixture {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.root);
    }
}

fn unique_root(label: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("system clock after epoch")
        .as_nanos();
    std::env::temp_dir().join(format!(
        "bitinf-pack-{label}-{}-{nanos}",
        std::process::id()
    ))
}

fn generate_fixture(label: &str) -> TempFixture {
    let root = unique_root(label);
    fs::create_dir_all(&root).expect("create temp fixture root");
    let script =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../scripts/make-pack-fixture.py");
    assert!(
        script.is_file(),
        "missing fixture script at {}",
        script.display()
    );
    let output = Command::new("python3")
        .arg(&script)
        .arg("--out")
        .arg(&root)
        .output()
        .expect("run fixture generator");
    assert!(
        output.status.success(),
        "fixture generator failed: status={} stdout={} stderr={}",
        output.status,
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(stdout.contains("canonical: 6 tensors, pool 896 B"));
    assert!(stdout.contains("native: 3 index rows, pool 128 B"));
    assert!(stdout.contains("fixtures written to"));
    println!("fixture generator output: {stdout}");
    TempFixture { root }
}

fn f32_bytes(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}

fn assert_read_window(model: &PackModel, name: &str, offset: u64, expected: &[u8]) {
    let mut raw = vec![0u8; expected.len()];
    model
        .read_tensor_raw_range(name, offset, &mut raw)
        .expect("raw range read");
    assert_eq!(raw, expected, "raw window {name} at {offset}");
    let mut engine = vec![0u8; expected.len()];
    model
        .read_tensor_engine_range(name, offset, &mut engine)
        .expect("engine range read");
    assert_eq!(engine, expected, "engine window {name} at {offset}");
}

#[test]
fn canonical_fixture_open_index_tensor_and_expert_reads() {
    let fixture = generate_fixture("canonical");
    let root = fixture.root.join("canonical");
    let model = PackModel::open(&root).expect("open canonical fixture");
    assert_eq!(model.root(), root.as_path());

    let info = model.index_info();
    assert_eq!(info.version, 3);
    assert_eq!(info.align, 64);
    assert_eq!(info.pool_bytes, 896);
    assert_eq!(info.tensor_count, 6);
    assert_eq!(model.tensors().len(), 6);
    let names: Vec<&str> = model.tensor_names().collect();
    assert_eq!(
        names,
        vec![
            "dense.f32",
            "dense.bf16",
            "dense.q2",
            "dense.q4k",
            "dense.iq4",
            "token_embd.weight",
        ]
    );
    assert_eq!(model.file_len(PackFileId::Dense), Some(800));
    assert_eq!(model.file_len(PackFileId::Embedding), Some(8));
    assert_eq!(model.file_len(PackFileId::Experts), Some(256));
    assert_eq!(model.file_len(PackFileId::Extra), None);

    // Index metadata and exact plane boundaries for a plain F32 tensor.
    let f32_tensor = model.tensor("dense.f32").expect("dense.f32 entry");
    assert_eq!(f32_tensor.file, PackFileId::Dense);
    assert_eq!(f32_tensor.kind, 2);
    assert_eq!(f32_tensor.src_offset, 0);
    assert_eq!(f32_tensor.src_bytes, 16);
    assert_eq!(f32_tensor.dst_offset, 0);
    assert_eq!(f32_tensor.dst_bytes, 16);
    assert_eq!((f32_tensor.ne0, f32_tensor.ne1), (2, 2));
    assert!(!f32_tensor.is_external());
    assert_eq!(f32_tensor.engine_bytes(), 16);
    let raw_f32 = model.read_tensor_raw("dense.f32").expect("raw dense.f32");
    assert_eq!(raw_f32, f32_bytes(&[1.0, -2.0, 0.5, 3.25]));
    assert_eq!(
        model
            .read_tensor_engine("dense.f32")
            .expect("engine dense.f32"),
        raw_f32
    );
    assert_read_window(&model, "dense.f32", 4, &raw_f32[4..12]);

    // Kind 1 narrows F32 source values to high-16 BF16 bytes.
    let bf16_tensor = model.tensor("dense.bf16").expect("dense.bf16 entry");
    assert_eq!(bf16_tensor.kind, 1);
    assert_eq!(bf16_tensor.src_bytes, 16);
    assert_eq!(bf16_tensor.dst_bytes, 8);
    let raw_bf16 = model.read_tensor_raw("dense.bf16").expect("raw dense.bf16");
    assert_eq!(raw_bf16, f32_bytes(&[1.5, -0.25, 0.0, 2.0]));
    let engine_bf16 = model
        .read_tensor_engine("dense.bf16")
        .expect("engine dense.bf16");
    assert_eq!(
        engine_bf16,
        vec![0xc0, 0x3f, 0x80, 0xbe, 0x00, 0x00, 0x00, 0x40]
    );
    let mut raw_bf16_window = [0u8; 4];
    model
        .read_tensor_raw_range("dense.bf16", 2, &mut raw_bf16_window)
        .expect("raw bf16 window");
    assert_eq!(raw_bf16_window, raw_bf16[2..6]);
    let mut engine_bf16_window = [0u8; 4];
    model
        .read_tensor_engine_range("dense.bf16", 2, &mut engine_bf16_window)
        .expect("engine bf16 window");
    assert_eq!(engine_bf16_window, engine_bf16[2..6]);

    // Canonical S2: packed codes stay byte-for-byte while fp16 scales widen to f32.
    let q2_tensor = model.tensor("dense.q2").expect("dense.q2 entry");
    assert_eq!(q2_tensor.kind, 0);
    assert_eq!(q2_tensor.code_bits, 2);
    assert!(q2_tensor.scales_fp16);
    assert_eq!(q2_tensor.codes_bytes, 64);
    assert_eq!(q2_tensor.scales_bytes, 16);
    assert_eq!(q2_tensor.offset_bytes, 0);
    assert_eq!(q2_tensor.src_bytes, 72);
    assert_eq!(q2_tensor.dst_bytes, 80);
    let raw_q2 = model.read_tensor_raw("dense.q2").expect("raw dense.q2");
    assert_eq!(raw_q2.len(), 72);
    assert_eq!(raw_q2[0], 0xb1, "first four 2-bit codes pack to 0xb1");
    let engine_q2 = model
        .read_tensor_engine("dense.q2")
        .expect("engine dense.q2");
    assert_eq!(engine_q2.len(), 80);
    assert_eq!(&engine_q2[..64], &raw_q2[..64]);
    assert_eq!(&engine_q2[64..68], &1.0f32.to_le_bytes());
    assert_eq!(&engine_q2[68..72], &0.5f32.to_le_bytes());
    assert_eq!(&engine_q2[72..76], &0.25f32.to_le_bytes());
    assert_eq!(&engine_q2[76..80], &0.125f32.to_le_bytes());
    let mut q2_scale_window = [0u8; 4];
    model
        .read_tensor_engine_range("dense.q2", 68, &mut q2_scale_window)
        .expect("q2 scale window");
    assert_eq!(q2_scale_window, 0.5f32.to_le_bytes());

    // F32 scales and offsets are positional copies.
    let q4k_tensor = model.tensor("dense.q4k").expect("dense.q4k entry");
    assert_eq!(q4k_tensor.kind, 0);
    assert_eq!(q4k_tensor.code_bits, 4);
    assert!(!q4k_tensor.scales_fp16);
    assert!(q4k_tensor.has_offset);
    assert_eq!(q4k_tensor.src_bytes, 384);
    assert_eq!(q4k_tensor.dst_bytes, 384);
    let raw_q4k = model.read_tensor_raw("dense.q4k").expect("raw dense.q4k");
    assert_eq!(raw_q4k.len(), 384);
    assert_eq!(
        model
            .read_tensor_engine("dense.q4k")
            .expect("engine dense.q4k"),
        raw_q4k
    );
    assert_read_window(&model, "dense.q4k", 100, &raw_q4k[100..108]);

    let iq4_tensor = model.tensor("dense.iq4").expect("dense.iq4 entry");
    assert_eq!(iq4_tensor.kind, 0);
    assert_eq!(iq4_tensor.code_bits, 4);
    assert_eq!(iq4_tensor.codebook, 1);
    assert!(!iq4_tensor.has_offset);
    let raw_iq4 = model.read_tensor_raw("dense.iq4").expect("raw dense.iq4");
    assert_eq!(raw_iq4.len(), 160);
    assert_eq!(raw_iq4[0], 0x52, "first two 4-bit codes pack to 0x52");
    assert_eq!(&raw_iq4[128..132], &0.125f32.to_le_bytes());
    assert_eq!(
        model
            .read_tensor_engine("dense.iq4")
            .expect("engine dense.iq4"),
        raw_iq4
    );
    assert_read_window(&model, "dense.iq4", 128, &raw_iq4[128..136]);

    // Embedding bytes live in embd.bin and are read through the embedding file id.
    let embd_tensor = model
        .tensor("token_embd.weight")
        .expect("token_embd.weight entry");
    assert_eq!(embd_tensor.file, PackFileId::Embedding);
    assert_eq!(embd_tensor.dst_offset, 832);
    assert_eq!(embd_tensor.dst_bytes, 8);
    let raw_embd = model
        .read_tensor_raw("token_embd.weight")
        .expect("raw token_embd.weight");
    assert_eq!(
        raw_embd,
        vec![0x00, 0x38, 0x00, 0xbc, 0x00, 0x40, 0x00, 0x00]
    );
    assert_eq!(
        model
            .read_tensor_engine("token_embd.weight")
            .expect("engine token_embd.weight"),
        raw_embd
    );

    // Manifest summary and manifest-derived expert layout.
    let manifest = model.manifest().expect("canonical manifest summary");
    assert_eq!(manifest.format_version, Some(1));
    assert_eq!(manifest.align, Some(64));
    assert_eq!(manifest.n_layers, Some(1));
    assert_eq!(manifest.n_experts_per_layer, Some(2));
    assert_eq!(manifest.tensor_entries, Some(6));
    let layout = model.expert_layout().expect("canonical expert layout");
    assert_eq!(layout.version, None);
    assert_eq!(layout.n_layers, 1);
    assert_eq!(layout.n_experts, 2);
    assert_eq!(layout.total_bytes, 256);
    assert!(!layout.is_per_expert());
    assert_eq!(layout.layers.len(), 1);
    assert_eq!(layout.layers[0].layer, 0);
    assert_eq!(layout.layers[0].offset, 0);
    assert_eq!(layout.layers[0].blob_bytes, 128);
    assert_eq!(model.expert_blob_len(0, 0).expect("blob len"), 128);
    assert_eq!(model.expert_blob_len(0, 1).expect("blob len"), 128);
    let expert_bytes: Vec<u8> = (0..256).map(|i| ((i * 13) % 251) as u8).collect();
    assert_eq!(
        model.read_expert_blob(0, 0).expect("expert 0 blob"),
        expert_bytes[..128]
    );
    assert_eq!(
        model.read_expert_blob(0, 1).expect("expert 1 blob"),
        expert_bytes[128..]
    );
    let mut expert_window = [0u8; 8];
    model
        .read_expert_blob_range(0, 1, 120, &mut expert_window)
        .expect("expert range");
    assert_eq!(expert_window, expert_bytes[248..256]);
    assert!(matches!(
        model.read_expert_blob(1, 0),
        Err(PackError::InvalidExpertIndex {
            layer: 1,
            expert: 0,
            n_layers: 1,
            n_experts: 2,
        })
    ));
    assert!(matches!(
        model.read_expert_blob(0, 2),
        Err(PackError::InvalidExpertIndex {
            layer: 0,
            expert: 2,
            n_layers: 1,
            n_experts: 2,
        })
    ));
    let mut too_long = [0u8; 8];
    assert!(matches!(
        model.read_expert_blob_range(0, 0, 124, &mut too_long),
        Err(PackError::RangeOutOfBounds {
            offset: 124,
            length: 8,
            available: 128,
            ..
        })
    ));
    assert!(model.tensor("missing.tensor").is_none());
    assert!(matches!(
        model.read_tensor_raw("missing.tensor"),
        Err(PackError::TensorNotFound { .. })
    ));
}

#[test]
fn native_fixture_open_external_tensor_and_native_expert_reads() {
    let fixture = generate_fixture("native");
    let root = fixture.root.join("native");
    let model = PackModel::open(&root).expect("open native fixture");
    assert_eq!(model.index_info().version, 4);
    assert_eq!(model.index_info().align, 64);
    assert_eq!(model.index_info().pool_bytes, 128);
    assert_eq!(model.index_info().tensor_count, 3);
    assert!(model.manifest().is_none());
    assert!(model.tokenizer().is_none());
    assert_eq!(model.file_len(PackFileId::Dense), Some(16));
    assert_eq!(model.file_len(PackFileId::Extra), Some(8));
    assert_eq!(model.file_len(PackFileId::Experts), Some(128));

    let names: Vec<&str> = model.tensor_names().collect();
    assert_eq!(names, vec!["native.f32", "native.served3d", "native.bf16"]);
    let raw_native_f32 = model.read_tensor_raw("native.f32").expect("raw native.f32");
    assert_eq!(raw_native_f32, f32_bytes(&[1.0, 2.0, 3.0, 4.0]));
    assert_eq!(
        model
            .read_tensor_engine("native.f32")
            .expect("engine native.f32"),
        raw_native_f32
    );

    let external = model
        .tensor("native.served3d")
        .expect("native.served3d entry");
    assert!(external.is_external());
    assert_eq!(external.src_bytes, 0);
    assert_eq!(external.dst_bytes, 0);
    assert_eq!(external.engine_bytes(), 0);
    assert_eq!(external.kind, 0);
    assert_eq!(external.ne2, 2);
    assert!(matches!(
        model.read_tensor_raw("native.served3d"),
        Err(PackError::TensorNotPacked { name }) if name == "native.served3d"
    ));
    let mut empty_window = [];
    assert!(matches!(
        model.read_tensor_raw_range("native.served3d", 0, &mut empty_window),
        Err(PackError::TensorNotPacked { name }) if name == "native.served3d"
    ));

    let bf16 = model.tensor("native.bf16").expect("native.bf16 entry");
    assert_eq!(bf16.file, PackFileId::Extra);
    assert_eq!(bf16.kind, 4);
    assert_eq!(bf16.src_offset, 0);
    assert_eq!(bf16.src_bytes, 8);
    assert_eq!(bf16.dst_offset, 64);
    assert_eq!(bf16.dst_bytes, 8);
    assert_eq!((bf16.ne0, bf16.ne1), (2, 2));
    let raw_extra = model
        .read_tensor_raw("native.bf16")
        .expect("raw native.bf16");
    assert_eq!(
        raw_extra,
        vec![0x80, 0x3f, 0x00, 0xc0, 0x00, 0x3f, 0x40, 0x40]
    );
    assert_eq!(
        model
            .read_tensor_engine("native.bf16")
            .expect("engine native.bf16"),
        raw_extra
    );
    assert_read_window(&model, "native.bf16", 2, &raw_extra[2..6]);

    let layout = model.expert_layout().expect("native expert layout");
    assert_eq!(layout.version, Some(4));
    assert_eq!(layout.n_layers, 1);
    assert_eq!(layout.n_experts, 2);
    assert_eq!(layout.total_bytes, 128);
    assert!(!layout.is_per_expert());
    assert_eq!(layout.layers.len(), 1);
    assert_eq!(layout.layers[0].layer, 0);
    assert_eq!(layout.layers[0].offset, 0);
    assert_eq!(layout.layers[0].blob_bytes, 64);
    assert_eq!(layout.layers[0].gate_up_type, 2);
    assert_eq!(layout.layers[0].down_type, 2);
    assert_eq!(
        layout.layers[0].source_shard.as_deref(),
        Some("gate,up,down")
    );
    assert_eq!(model.expert_blob_len(0, 0).expect("blob len"), 64);
    assert_eq!(model.expert_blob_len(0, 1).expect("blob len"), 64);
    let native_experts: Vec<u8> = (0..128).map(|i| ((i * 17) % 253) as u8).collect();
    assert_eq!(
        model.read_expert_blob(0, 0).expect("native expert 0"),
        native_experts[..64]
    );
    assert_eq!(
        model.read_expert_blob(0, 1).expect("native expert 1"),
        native_experts[64..]
    );
    let mut expert_window = [0u8; 4];
    model
        .read_expert_blob_range(0, 0, 60, &mut expert_window)
        .expect("native expert range");
    assert_eq!(expert_window, native_experts[60..64]);
    let mut too_long = [0u8; 4];
    assert!(matches!(
        model.read_expert_blob_range(0, 0, 62, &mut too_long),
        Err(PackError::RangeOutOfBounds {
            offset: 62,
            length: 4,
            available: 64,
            ..
        })
    ));
}

#[test]
fn sparse_high_offset_reads_are_lazy_and_windowed() {
    let fixture = generate_fixture("sparse");
    let root = fixture.root.join("sparse");
    fs::create_dir_all(&root).expect("create sparse fixture dir");
    let high_offset: u64 = 64 * 1024 * 1024;
    let payload: Vec<u8> = (0..64u8)
        .map(|i| i.wrapping_mul(3).wrapping_add(7))
        .collect();

    let dense_path = root.join("dense.bin");
    let mut dense = File::create(&dense_path).expect("create sparse dense.bin");
    dense
        .set_len(high_offset + payload.len() as u64)
        .expect("set sparse dense.bin length");
    dense
        .seek(SeekFrom::Start(high_offset))
        .expect("seek to high offset");
    dense
        .write_all(&payload)
        .expect("write high-offset payload");
    dense.flush().expect("flush high-offset payload");

    let index = format!(
        "# bitinf pack index v4 -- sparse high-offset integration fixture\n# align 64 pool 64 tensors 1\nsparse.high 0 2 {high_offset} 64 0 64 16 1 1 0 0 0 0 0 0 0 0 0 0\n"
    );
    fs::write(root.join("index.txt"), index).expect("write sparse index");

    let model = PackModel::open(&root).expect("open sparse fixture without reading full payload");
    assert_eq!(model.index_info().version, 4);
    assert_eq!(model.index_info().pool_bytes, 64);
    assert_eq!(
        model.file_len(PackFileId::Dense),
        Some(high_offset + payload.len() as u64)
    );
    let tensor = model.tensor("sparse.high").expect("sparse tensor entry");
    assert_eq!(tensor.kind, 2);
    assert_eq!(tensor.src_offset, high_offset);
    assert_eq!(tensor.src_bytes, 64);
    assert_eq!(tensor.dst_bytes, 64);

    let raw = model
        .read_tensor_raw("sparse.high")
        .expect("raw sparse full tensor");
    assert_eq!(raw, payload);
    let mut high_window = [0u8; 16];
    model
        .read_tensor_raw_range("sparse.high", 24, &mut high_window)
        .expect("raw sparse high-offset window");
    assert_eq!(high_window, payload[24..40]);
    let mut engine_window = [0u8; 16];
    model
        .read_tensor_engine_range("sparse.high", 40, &mut engine_window)
        .expect("engine sparse high-offset window");
    assert_eq!(engine_window, payload[40..56]);
    let mut beyond = [0u8; 8];
    assert!(matches!(
        model.read_tensor_raw_range("sparse.high", 60, &mut beyond),
        Err(PackError::RangeOutOfBounds {
            offset: 60,
            length: 8,
            available: 64,
            ..
        })
    ));
    println!(
        "sparse fixture: file_len={} high_offset={} window_reads=2",
        high_offset + payload.len() as u64,
        high_offset
    );
}
