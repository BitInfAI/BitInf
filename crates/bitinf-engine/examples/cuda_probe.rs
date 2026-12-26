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
        match backend.upload_raw(matrix_bytes) {
            Ok(handle) => {
                match backend.gemv_f32_multi_device(handle, &vectors_multi, 2, 3, 2) {
                    Ok(values) => println!("gemv f32 multi device: {values:?}"),
                    Err(error) => println!("gemv f32 multi device error: {error}"),
                }
                let _ = backend.free_raw(handle);
            }
            Err(error) => println!("gemv f32 multi upload error: {error}"),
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
    }
}
