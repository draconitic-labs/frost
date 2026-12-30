use super::*;

fn model() -> Footprint {
    Footprint {
        body: (0..=6).map(|i| i * 100).collect(),
        final_weights: 120,
        workspace: [20, 40],
        kv_page_per_layer: 10,
        cpu_page_per_layer: 10,
        context: 999,
        host_cpu: 10000,
        host_cuda: 1000,
        bridge: 400,
        cuda: true,
    }
}

fn gpu(uuid: &str, ordinal: usize, bytes: usize) -> Gpu {
    Gpu {
        uuid: uuid.into(),
        ordinal,
        name: uuid.into(),
        compute_capability: (8, 9),
        display_active: Some(false),
        free_bytes: bytes,
        total_bytes: bytes,
        usable_bytes: bytes,
    }
}

fn devices() -> Vec<Gpu> {
    vec![gpu("small", 0, 650), gpu("large", 1, 1100)]
}

#[test]
fn pool_promises_force_a_feasible_split_before_upload() -> Result<()> {
    let m = model();
    let mut pair = devices();
    let pool = crate::engine::LoadPool::with_heap([1; 16], 1100, 500);
    pair[1].usable_bytes = pool.device_budget([1; 16], (256 << 20) + 1100, 1 << 30, Some(false));
    let plan = m.choose(16, 1000, 1 << 20, pair, None)?;
    let selected = plan.selected.unwrap();
    assert_eq!(selected.stages.len(), 2);
    for stage in selected.stages {
        assert!(stage.required_bytes <= plan.devices[stage.ordinal].usable_bytes);
    }
    Ok(())
}

#[test]
fn pooled_cpu_plan_includes_the_loaded_working_set_and_active_claim() -> Result<()> {
    use crate::engine::{Claim, LoadPool, Model};
    let dir = tempfile::tempdir()?;
    let path = crate::pack::fixture::write(dir.path(), [1, 2, 3, 4, 5, 6, 0, 7], true, "unknown")?;
    let model = Model::open(&path, Placement::Cpu)?;
    let claim = Claim {
        state: None,
        extent: 16,
        idle: false,
        host_extra: 0,
    };
    let usage = model.allocation(&[claim], 0)?;
    let fixed = model.allocation(&[], 0)?.host;
    let footprint = Footprint::read(&path)?;
    assert!(!footprint.cuda);
    assert_eq!(
        fixed + crate::engine::control_bytes(32, 0),
        footprint.host_cpu
    );
    let needed = footprint.evaluate(&[], 16, 0, usize::MAX).host_bytes;
    assert_eq!(
        needed,
        usage.host + PAGE * crate::engine::CONTROL_PER_POSITION
    );
    let total = usage.host + needed;
    let bookings = [(&model, usage)];
    let plan = |limit| {
        let pool = LoadPool::with_claims(&bookings, limit)?;
        footprint.choose(16, 0, pool.host_budget(usize::MAX), vec![], None)
    };
    assert!(plan(total)?.selected.is_some());
    assert!(plan(total - 1)?.selected.is_none());
    Ok(())
}

#[test]
fn dense_split_checks_pinned_slots_within_the_host_budget() -> Result<()> {
    let m = model();
    let plan = |pinned| m.choose_in(160, 1000, 1 << 20, pinned, devices(), None);
    assert_eq!(plan(m.bridge)?.selected.unwrap().stages.len(), 2);
    assert!(plan(m.bridge - 1)?.selected.unwrap().stages.is_empty());
    Ok(())
}

#[test]
fn both_orders_all_cuts_and_private_tail() {
    let m = model();
    let single = m.choose(16, 1000, 1 << 20, devices(), None).unwrap();
    let short = single.selected.unwrap();
    assert_eq!(short.stages.len(), 1);
    assert_eq!(short.stages[0].uuid, "large");
    assert_eq!(short.stages[0].required_bytes, 720 + 40 + 2 * 60);
    assert_eq!(short.max_positions, 64);
    for flipped in [false, true] {
        let mut pair = devices();
        if flipped {
            pair.reverse();
            pair[0].ordinal = 0;
            pair[1].ordinal = 1;
        }
        let result = m.choose(160, 1000, 1 << 20, pair, None).unwrap();
        assert_eq!(result.cuda_candidates, 12);
        let long = result.selected.unwrap();
        assert_eq!(long.bridge_bytes, 400);
        assert_eq!(long.stages.len(), 2);
        assert_eq!(long.stages[0].layers, 2);
        assert_eq!(long.stages[0].uuid, "small");
        assert_eq!(long.stages[0].ordinal, usize::from(flipped));
        assert_eq!(long.stages[1].first_layer, 2);
        assert_eq!(long.stages[1].weight_bytes, 520);
        assert_eq!(long.stages[1].kv_bytes, 440);
        assert_eq!(long.max_positions, 192);
        assert_eq!(long.limiting_resource, "large memory");
    }
}

#[test]
fn measured_costs_include_both_handoffs_and_override_capacity_preference() {
    let m = model();
    let rate = |layer_us, head_us| RowCost {
        layer_us,
        head_us,
        upload_us: 2.,
        download_us: 3.,
    };
    let mut costs = Costs::from([("large".into(), rate(1., 100.))]);
    assert!(
        m.choose(160, 1000, 1 << 20, devices(), Some(&costs))
            .is_err()
    );
    costs.insert("small".into(), rate(2., 1.));
    let result = m
        .choose(160, 1000, 1 << 20, devices(), Some(&costs))
        .unwrap()
        .selected
        .unwrap();
    assert_eq!(result.stages[0].uuid, "large");
    assert_eq!(result.stages[1].layers, 1);
    assert_eq!(result.estimated_row_us, Some(5. + 2. + 10. + 1.));
    costs.get_mut("small").unwrap().head_us = f64::NAN;
    assert!(
        m.choose(160, 1000, 1 << 20, devices(), Some(&costs))
            .is_err()
    );
}

#[test]
fn host_bridge_weight_limit_and_explicit_fallback() {
    let m = model();
    let exact = 1000 + 400 + 11 * (32 * PAGE + 2 * 256);
    let fits = m.choose(160, 1000, exact, devices(), None).unwrap();
    assert_eq!(fits.selected.unwrap().host_bytes, exact);
    let no_bridge = m.choose(160, 1000, exact - 1, devices(), None).unwrap();
    assert_eq!(no_bridge.max_positions, 144);
    assert!(no_bridge.execution().is_err());
    assert_eq!(
        no_bridge.largest_cuda.unwrap().limiting_resource,
        "host memory"
    );
    let fallback = m.choose(160, 50, 1 << 20, devices(), None).unwrap();
    assert!(matches!(
        fallback.execution().unwrap(),
        (Placement::Cpu, None, Program::Reference)
    ));
    assert!(
        fallback
            .largest_cuda
            .unwrap()
            .limiting_resource
            .ends_with("weight limit")
    );
    let host = m.host_cpu + 2 * (32 * PAGE + 256 * 6 + 6 * 10);
    let none = m.choose(17, usize::MAX, host, vec![], None).unwrap();
    assert!(none.selected.is_none());
    assert_eq!(none.max_positions, 16);
    let huge = m
        .choose(usize::MAX, usize::MAX, usize::MAX, devices(), None)
        .unwrap();
    assert_eq!(huge.max_positions, m.context);
    assert!(huge.execution().is_err());
}

#[test]
fn aliases_do_not_create_a_second_heap() {
    let result = model()
        .choose(
            160,
            1000,
            1 << 20,
            vec![gpu("same", 0, 650), gpu("same", 1, 650)],
            None,
        )
        .unwrap();
    assert_eq!(result.feasible_cuda_candidates, 0);
    assert!(result.selected.unwrap().stages.is_empty());
}

#[test]
fn extensionless_gguf_prices_resident_bf16_and_reference_fp32_separately() -> Result<()> {
    let file = tempfile::NamedTempFile::new()?;
    fs::write(file.path(), crate::gguf::tests::fixture(false))?;
    let m = Footprint::gguf(file.path())?;
    assert!(m.cuda);
    assert_eq!(m.cpu_page_per_layer, 4 * m.kv_page_per_layer);
    let devices = || vec![gpu("usable", 0, 1 << 30)];
    let report = m.choose(16, 1 << 30, usize::MAX, devices(), None)?;
    let stage = &report.selected.unwrap().stages[0];
    assert_eq!(stage.kv_bytes, 2 * m.depth() * m.kv_page_per_layer);
    assert_eq!(stage.weight_bytes, m.body[m.depth()] + m.final_weights);
    let fallback = m.choose(16, 1, usize::MAX, devices(), None)?;
    assert!(matches!(
        fallback.execution()?,
        (Placement::Cpu, None, Program::Reference)
    ));
    Ok(())
}

#[test]
#[ignore = "requires a CUDA driver and supported device"]
fn live_inventory_and_optional_local_pack() {
    let (devices, unavailable) = inventory::probe(&Default::default());
    assert!(!devices.is_empty(), "{unavailable:?}");
    for d in devices {
        inventory::verify(d.ordinal, &d.uuid).unwrap();
        assert!(d.usable_bytes <= d.free_bytes.saturating_sub(256 << 20));
        if d.display_active != Some(false) {
            assert!(d.usable_bytes <= d.total_bytes.saturating_sub(2 << 30));
        }
    }
    if let Some(path) = std::env::var_os("DRACONITIC_TEST_PACK") {
        let report = plan(Path::new(&path), 32768, 3 << 30, None).unwrap();
        eprintln!("{}", serde_json::to_string(&report).unwrap());
        if let Some(selected) = &report.selected {
            report.execution().unwrap();
            assert!(selected.max_positions >= 32768);
            for stage in &selected.stages {
                let d = report
                    .devices
                    .iter()
                    .find(|d| d.uuid == stage.uuid)
                    .unwrap();
                assert!(stage.required_bytes <= d.usable_bytes);
                assert!(stage.weight_bytes <= 3 << 30);
            }
        }
    }
}

fn hybrid_model() -> hybrid::Hybrid {
    use crate::qwen::{DEPTH, admission::WorkingSet};
    let mut layers = [WorkingSet {
        peak: 1 << 20,
        shared: 1 << 20,
        experts: 400 << 20,
    }; DEPTH];
    layers[DEPTH - 1].peak = 16 << 20;
    layers[DEPTH - 1].shared += 16 << 20;
    hybrid::Hybrid {
        vocab: 248_320,
        layers,
        source: HybridSource {
            body_file_bytes: 17 << 30,
            lexical_file_bytes: 20 << 30,
            host_working_set_bytes: 256 << 20,
        },
    }
}

#[test]
fn hybrid_exact_heap_and_page_growth_keep_native_cpu_fallback() {
    let model = hybrid_model();
    let limit = 128 << 20;
    let roomy = gpu("a", 0, 1 << 30);
    let candidate = model.evaluate(&[(&roomy, 40)], 64, limit, usize::MAX);
    let stage = &candidate.stages[0];
    let details = stage.hybrid.as_ref().unwrap();
    assert_eq!(stage.weight_bytes, 16 << 20);
    assert_eq!(details.weight_cache_limit_bytes, Some(limit));
    assert_eq!(details.expert_bank_bytes, 40 * (400usize << 20));
    assert_eq!(
        stage.required_bytes,
        stage.weight_bytes + stage.workspace_bytes + stage.kv_bytes + details.recurrent_bytes
    );
    let dev = || vec![gpu("a", 0, stage.required_bytes)];
    let exact = model
        .choose(64, limit, usize::MAX, dev(), None)
        .unwrap()
        .selected
        .unwrap();
    assert_eq!(exact.max_positions, 64);
    assert_eq!(
        exact.stages[0]
            .hybrid
            .as_ref()
            .unwrap()
            .weight_cache_limit_bytes,
        Some(stage.weight_bytes)
    );
    let fallback = model.choose(65, limit, usize::MAX, dev(), None).unwrap();
    assert!(matches!(
        fallback.execution().unwrap(),
        (Placement::Cpu, None, Program::Native)
    ));
    assert_eq!(fallback.largest_cuda.unwrap().max_positions, 64);
    let invalid = model
        .choose(usize::MAX, limit, usize::MAX, vec![], None)
        .unwrap();
    assert_eq!(invalid.max_positions, 1_048_576);
    assert!(invalid.execution().is_err());
}

#[test]
fn hybrid_all_physical_cuts_host_bridge_and_cold_prices() {
    let model = hybrid_model();
    let limit = 128 << 20;
    let large = gpu("b", 1, 1 << 30);
    let need = model.evaluate(&[(&large, 2), (&large, 40)], 65, limit, usize::MAX);
    assert_eq!(need.bridge_bytes, 2 * 16 * 8192 * 4);
    let pair = || {
        vec![
            gpu("a", 0, need.stages[0].required_bytes),
            gpu("b", 1, 1 << 30),
        ]
    };
    let report = model
        .choose(65, limit, need.host_bytes, pair(), None)
        .unwrap();
    assert_eq!(report.cuda_candidates, 2 + 2 * 38);
    let selected = report.selected.unwrap();
    assert_eq!(selected.stages.len(), 1);
    assert_eq!(selected.estimated_row_us, None);
    let price = |layer_us| RowCost {
        layer_us,
        head_us: 10.,
        upload_us: 1.,
        download_us: 1.,
    };
    let prices = Costs::from([("a".into(), price(1.)), ("b".into(), price(10.))]);
    let best = |host| {
        model
            .choose(65, limit, host, pair(), Some(&prices))
            .unwrap()
            .selected
            .unwrap()
    };
    let split = best(need.host_bytes);
    assert_eq!(split.stages[0].uuid, "a");
    assert_eq!(split.stages[1].first_layer, 2);
    assert_eq!(split.estimated_row_us, Some(4. + 2. + 38. * 10. + 10.));
    assert_eq!(split.max_positions, 65);
    let single = best(need.host_bytes - 1);
    assert_eq!(single.stages.len(), 1);
    assert_eq!(single.stages[0].uuid, "b");
}

#[test]
fn reject_ambiguous_or_wrong_hybrid_shard_before_device_probe() {
    let temp = tempfile::tempdir().unwrap();
    for name in ["a", "b"] {
        fs::write(temp.path().join(format!("{name}-00001-of-00002.gguf")), []).unwrap();
    }
    assert!(
        plan(temp.path(), 1, 0, None)
            .unwrap_err()
            .to_string()
            .contains("multiple GGUF")
    );
    assert!(hybrid::Hybrid::read(Path::new("model-00002-of-00002.gguf")).is_err());
}
