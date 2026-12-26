use bitinf_engine::tensors::DType;

const PROBE_EXPERT_DTYPES: [DType; 6] = [
    DType::IQ2_S,
    DType::IQ3_XXS,
    DType::IQ3_S,
    DType::IQ4_XS,
    DType::IQ4_NL,
    DType::Q2_0,
];

/// Deterministic synthetic raw matrix bytes for any grouped-expert dtype:
/// finite f16 scale (~2^-5) plus pseudo-random payload bytes per block. The
/// dequant kernels mask payload bytes into table indices, so every block
/// pattern decodes to finite values without dtype-specific packing helpers.
fn synthetic_quant_raw(dtype: DType, rows: usize, cols: usize, seed: u64) -> Vec<u8> {
    let block_elements = dtype.block_elements();
    let block_bytes = dtype.block_bytes();
    assert_eq!(cols % block_elements, 0, "{} columns", dtype.name());
    let blocks_per_row = cols / block_elements;
    let mut raw = vec![0u8; rows * blocks_per_row * block_bytes];
    let mut state = seed ^ 0x9e37_79b9_7f4a_7c15;
    for block in 0..rows * blocks_per_row {
        let base = block * block_bytes;
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let half_bits: u16 = 0x2800 | ((state >> 32) as u16 & 0x03ff);
        raw[base..base + 2].copy_from_slice(&half_bits.to_le_bytes());
        for byte in 2..block_bytes {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            raw[base + byte] = (state >> 40) as u8;
        }
    }
    raw
}

fn probe_seeded(seed: u64, len: usize) -> Vec<f32> {
    let mut state = seed;
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let unit = ((state >> 40) as f32) / ((1u64 << 24) as f32);
        out.push((unit * 2.0 - 1.0) * 1.75);
    }
    out
}

/// Compare the grouped expert batch against the per-expert fused batch for
/// every quantized expert dtype the launcher dispatches, and print one
/// `grouped expert batch <TYPE>: ...` line per dtype.
fn probe_grouped_expert_batches(backend: &bitinf_engine::cuda_backend::CudaBackend) {
    let hidden = 256usize;
    let intermediate = 256usize;
    let tokens = 6usize;
    let expert_count = 3usize;
    let inputs: Vec<Vec<f32>> = (0..tokens)
        .map(|token| probe_seeded(0x900 + token as u64, hidden))
        .collect();
    let flat_input: Vec<f32> = inputs.iter().flatten().copied().collect();
    // Uneven groups [1,4,1]: expert 1 serves four tokens, the others one.
    let groups: Vec<(usize, Vec<usize>)> = vec![(0, vec![2]), (1, vec![0, 3, 4, 5]), (2, vec![1])];
    let mut group_offsets = vec![0i32];
    let mut selection_rows: Vec<i32> = Vec::new();
    for (_, rows) in &groups {
        selection_rows.extend(rows.iter().map(|&token| token as i32));
        group_offsets.push(selection_rows.len() as i32);
    }
    for dtype in PROBE_EXPERT_DTYPES {
        let dtype_id = dtype.ggml_type_id() as i32;
        let block_bytes = dtype.block_bytes();
        let block_elements = dtype.block_elements();
        let mut gate_handles = Vec::new();
        let mut up_handles = Vec::new();
        let mut down_handles = Vec::new();
        let mut upload_error = None;
        for expert in 0..expert_count {
            let gate = synthetic_quant_raw(dtype, intermediate, hidden, 0x100 + expert as u64);
            let up = synthetic_quant_raw(dtype, intermediate, hidden, 0x200 + expert as u64);
            let down = synthetic_quant_raw(dtype, hidden, intermediate, 0x300 + expert as u64);
            match (
                backend.upload_raw(&gate),
                backend.upload_raw(&up),
                backend.upload_raw(&down),
            ) {
                (Ok(gate), Ok(up), Ok(down)) => {
                    gate_handles.push(gate);
                    up_handles.push(up);
                    down_handles.push(down);
                }
                (gate, up, down) => {
                    if let Ok(handle) = gate {
                        gate_handles.push(handle);
                    }
                    if let Ok(handle) = up {
                        up_handles.push(handle);
                    }
                    if let Ok(handle) = down {
                        down_handles.push(handle);
                    }
                    upload_error = Some(format!("expert {expert}: upload failed"));
                    break;
                }
            }
        }
        if let Some(error) = upload_error {
            println!("grouped expert batch {}: {error}", dtype.name());
        } else {
            match backend.expert_grouped_batch(
                &gate_handles,
                &up_handles,
                &down_handles,
                &group_offsets,
                &selection_rows,
                &flat_input,
                tokens,
                hidden,
                intermediate,
                dtype_id,
                block_bytes,
                block_elements,
                dtype_id,
                block_bytes,
                block_elements,
            ) {
                Ok(grouped) => {
                    let mut exact = 0usize;
                    let mut total = 0usize;
                    let mut max_abs = 0.0f32;
                    let mut first_mismatch: Option<(usize, usize, usize, f32, f32)> = None;
                    let mut reference_error = None;
                    for (selection, &token) in selection_rows.iter().enumerate() {
                        let token = token as usize;
                        let expert = groups
                            .iter()
                            .find(|(_, rows)| rows.contains(&token))
                            .map(|(expert, _)| *expert)
                            .expect("selection belongs to a group");
                        let reference = match backend.expert_fused_batch(
                            &[gate_handles[expert]],
                            &[up_handles[expert]],
                            &[down_handles[expert]],
                            &inputs[token],
                            hidden,
                            intermediate,
                            dtype_id,
                            block_bytes,
                            block_elements,
                            dtype_id,
                            block_bytes,
                            block_elements,
                        ) {
                            Ok(reference) => reference,
                            Err(error) => {
                                reference_error =
                                    Some(format!("fused expert batch error: {error}"));
                                break;
                            }
                        };
                        let row = &grouped[selection * hidden..(selection + 1) * hidden];
                        for (col, (actual, expected)) in row.iter().zip(&reference).enumerate() {
                            total += 1;
                            if actual.to_bits() == expected.to_bits() {
                                exact += 1;
                            } else if first_mismatch.is_none() {
                                first_mismatch = Some((selection, token, col, *actual, *expected));
                            }
                            max_abs = max_abs.max((actual - expected).abs());
                        }
                    }
                    match reference_error {
                        Some(error) => println!("grouped expert batch {}: {error}", dtype.name()),
                        None => {
                            println!(
                                "grouped expert batch {}: max_abs_diff={max_abs} bit-exact {exact}/{total} len={} tokens={tokens} group_sizes=[1,4,1]",
                                dtype.name(),
                                grouped.len()
                            );
                            if exact != total {
                                println!(
                                    "grouped expert batch {}: first_mismatch={first_mismatch:?} (selection, token, col, grouped, fused)",
                                    dtype.name()
                                );
                            }
                        }
                    }
                }
                Err(error) => println!("grouped expert batch {} error: {error}", dtype.name()),
            }
        }
        for handle in gate_handles
            .into_iter()
            .chain(up_handles)
            .chain(down_handles)
        {
            let _ = backend.free_raw(handle);
        }
    }
}

fn main() {
    let probe = bitinf_engine::cuda_backend::probe_cuda();
    println!("{probe:#?}");
    let backend = bitinf_engine::cuda_backend::CudaBackend::open();
    println!(
        "accelerated={} reason={:?}",
        backend.is_accelerated(),
        backend.fallback_reason()
    );
    let matrix = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
    let vector = [1.0f32, 1.0];
    match backend.gemv_f32(&matrix, 3, 2, &vector) {
        Ok(values) => println!("gemv: {values:?}"),
        Err(error) => println!("gemv error: {error}"),
    }
    if backend.is_accelerated() {
        let matrix_bytes =
            unsafe { std::slice::from_raw_parts(matrix.as_ptr().cast::<u8>(), matrix.len() * 4) };
        match backend.upload_raw(matrix_bytes) {
            Ok(handle) => {
                match backend.gemv_f32_device(handle, &vector, 3, 2) {
                    Ok(values) => println!("gemv f32 device: {values:?}"),
                    Err(error) => println!("gemv f32 device error: {error}"),
                }
                let _ = backend.free_raw(handle);
            }
            Err(error) => println!("gemv f32 upload error: {error}"),
        }
        let mut raw = vec![0u8; 18];
        raw[0..2].copy_from_slice(&0x3c00u16.to_le_bytes());
        let q2_input = vec![1.0f32; 64];
        match backend.gemv_quant_raw(&raw, &q2_input, 1, 64, 1, 18, 42, 64) {
            Ok(values) => println!("quant gemv Q2_0: {values:?}"),
            Err(error) => println!("quant gemv error: {error}"),
        }
        match backend.upload_raw(&raw) {
            Ok(handle) => {
                match backend.gemv_quant_raw_device(handle, &q2_input, 1, 64, 1, 18, 42, 64) {
                    Ok(values) => println!("quant gemv device cache Q2_0: {values:?}"),
                    Err(error) => println!("quant gemv device error: {error}"),
                }
                if let Err(error) = backend.free_raw(handle) {
                    println!("quant raw free error: {error}");
                }
            }
            Err(error) => println!("quant raw upload error: {error}"),
        }
        let mut positive_raw = vec![0u8; 64 * 18];
        for row in 0..64usize {
            let base = row * 18;
            positive_raw[base..base + 2].copy_from_slice(&0x3c00u16.to_le_bytes());
            positive_raw[base + 2..base + 18].fill(0xff);
        }
        match backend.upload_raw(&positive_raw) {
            Ok(handle) => {
                let input = vec![1.0f32; 64];
                match backend.expert_fused_batch(
                    &[handle],
                    &[handle],
                    &[handle],
                    &input,
                    64,
                    64,
                    42,
                    18,
                    64,
                    42,
                    18,
                    64,
                ) {
                    Ok(values) => println!(
                        "fused expert batch: first={:?} len={}",
                        values.first(),
                        values.len()
                    ),
                    Err(error) => println!("fused expert batch error: {error}"),
                }
                let _ = backend.free_raw(handle);
            }
            Err(error) => println!("fused raw upload error: {error}"),
        }
        let matrix_b = [6.0f32, 5.0, 4.0, 3.0, 2.0, 1.0];
        let bytes_b = unsafe {
            std::slice::from_raw_parts(matrix_b.as_ptr().cast::<u8>(), matrix_b.len() * 4)
        };
        match (
            backend.upload_raw(matrix_bytes),
            backend.upload_raw(bytes_b),
        ) {
            (Ok(handle_a), Ok(handle_b)) => {
                match backend.gemv_f32_dual_device(handle_a, handle_b, &vector, 3, 3, 2) {
                    Ok((a, b)) => println!("gemv f32 dual device: a={a:?} b={b:?}"),
                    Err(error) => println!("gemv f32 dual device error: {error}"),
                }
                let _ = backend.free_raw(handle_a);
                let _ = backend.free_raw(handle_b);
                let matrix_c = [1.0f32, 1.0];
                let bytes_c = unsafe {
                    std::slice::from_raw_parts(matrix_c.as_ptr().cast::<u8>(), matrix_c.len() * 4)
                };
                if let Ok(handle_c) = backend.upload_raw(bytes_c) {
                    if let Ok(handle_a) = backend.upload_raw(matrix_bytes) {
                        match backend.gemv_f32_dual_device(handle_a, handle_c, &vector, 3, 1, 2) {
                            Ok((a, c)) => {
                                println!("gemv f32 dual mismatched rows: a={a:?} b={c:?}")
                            }
                            Err(error) => println!("gemv f32 dual mismatched rows error: {error}"),
                        }
                        let _ = backend.free_raw(handle_a);
                    }
                    let _ = backend.free_raw(handle_c);
                }
            }
            _ => println!("gemv f32 dual upload error"),
        }
        let vectors_multi = [1.0f32, 1.0, 1.0, 0.0];
        if let Ok(handle) = backend.upload_raw(matrix_bytes) {
            match backend.gemv_f32_multi_device(handle, &vectors_multi, 2, 3, 2) {
                Ok(values) => println!("gemv f32 multi device: {values:?}"),
                Err(error) => println!("gemv f32 multi device error: {error}"),
            }
            let _ = backend.free_raw(handle);
        } else {
            println!("gemv f32 multi upload error");
        }
        let mut state = vec![0.0f32; 2 * 2 * 2];
        let q = [1.0f32, 0.0];
        let k = [1.0f32, 0.0];
        let v = [1.0f32, 2.0, 1.0, 2.0];
        let gates = [0.0f32, 0.0];
        let betas = [1.0f32, 1.0];
        let mut out = vec![0.0f32; 4];
        match backend.gdn_update(&mut state, &q, &k, &v, &gates, &betas, &mut out, 1, 2, 2, 0) {
            Ok(()) => println!(
                "gdn update: first={:?} out={out:?} state={state:?}",
                out.first()
            ),
            Err(error) => println!("gdn update error: {error}"),
        }
        let mut state_device = vec![0.0f32; 8];
        let state_bytes = unsafe {
            std::slice::from_raw_parts(state_device.as_ptr().cast::<u8>(), state_device.len() * 4)
        };
        match backend.upload_raw(state_bytes) {
            Ok(handle) => {
                let mut out_device = vec![0.0f32; 4];
                match backend.gdn_update_device(
                    handle,
                    &q,
                    &k,
                    &v,
                    &gates,
                    &betas,
                    &mut out_device,
                    1,
                    2,
                    2,
                    0,
                ) {
                    Ok(()) => {
                        let _ = backend.gdn_state_download(handle, &mut state_device);
                        println!("gdn update device: out={out_device:?} state={state_device:?}");
                    }
                    Err(error) => println!("gdn update device error: {error}"),
                }
                let _ = backend.free_raw(handle);
            }
            Err(error) => println!("gdn state upload error: {error}"),
        }
        probe_grouped_expert_batches(&backend);
    }
}
