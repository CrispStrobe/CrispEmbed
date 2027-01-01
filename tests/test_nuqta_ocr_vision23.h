// Replay the last 4B vision block at matched source boundaries.
void vision23(diagnostic & test, const core_gguf::tensor_map & tensors) {
    require(test.ref.meta("general.architecture") == "nuqta_ocr_vision23" && test.ref.tensor_names().size() == 28,
            "vision23 inventory");
    vision_weights weights;
    require(map_probe_vision(tensors, weights), "vision23 weights");
    const auto config = vision_profile();
    constexpr int block = 23;
    const auto shape = test.ref.shape("input.pixel_values");
    require(shape.size() == 2 && shape[0] == config.patch_width && shape[1] > 0 && shape[1] <= 1024, "patch shape");
    const int n = int(shape[1]), w = config.width, m = config.intermediate;
    const dims hidden{ w, n }, rotary{ w / config.heads, n };
    const auto g = test.values("input.image_grid_thw", { 3, 1 });
    for (auto v : g) require(v >= 1 && v <= 1024 && v == std::floor(v), "vision23 grid");
    const std::vector<int> grid(g.begin(), g.end());
    require(grid[0] == 1 && grid[1] * grid[2] == n, "vision23 patch count");

    const string p = "prefill.vision.", q = p + "probe.23.";
    const auto cosine = test.values(p + "rotary_cos", rotary), sine = test.values(p + "rotary_sin", rotary);
    const auto pixels = test.values("input.pixel_values", shape);
    vision_outputs v;
    require(vision_cpu(weights, config, pixels.data(), n, grid, threads, v) && v.hidden.size() == 24,
            "vision23 forward");
    test.measure(p + "layer.22", v.hidden[22], hidden);
    test.measure(p + "layer.23", v.hidden[23], hidden);
    test.measure(p + "merger", v.merged, { config.output, n / (config.merge * config.merge) });
    test.measure(p + "rotary_cos", v.rotary_cos, rotary);
    test.measure(p + "rotary_sin", v.rotary_sin, rotary);
    qwen35_compare(test.ref, p + "layer.23", v.hidden[23]);

    auto add = [](floats a, const floats & b) {
        require(a.size() == b.size(), "vision23 residual");
        for (size_t i = 0; i < a.size(); ++i) a[i] += b[i];
        return a;
    };
    auto op = [&](const string & name, const floats & input, const floats & cos, const floats & sin) {
        floats y;
        require(vision_test_operator_cpu(weights, config, block, name.c_str(), input, grid, cos, sin, threads, y),
                name);
        return y;
    };
    auto matched = [&](const string & name, const floats & input, int width) {
        const auto key = q + name;
        test.measure("matched." + key, op(name, input, cosine, sine), { width, n }, false, key);
        return test.values(key, { width, n });
    };
    const auto source = test.values(p + "layer.22", hidden);
    const auto norm = matched("norm1", source, w);
    const auto qkv = matched("qkv", norm, 3 * w);
    const auto pool = matched("pooled", qkv, w);
    const auto residual = add(source, matched("attention", pool, w));
    const auto norm2 = matched("norm2", residual, w);
    const auto up = matched("up", norm2, m);
    const auto act = matched("activation", up, m);
    const auto down = matched("down", act, w);
    require(add(residual, down) == test.values(p + "layer.23", hidden), "vision23 source residual");

    auto compose = [&](const floats & input, const floats & cos, const floats & sin, bool report) {
        auto apply = [&](const string & name, const floats & x, int width) {
            auto result = op(name, x, cos, sin);
            if (report) test.measure("isolated." + q + name, result, { width, n }, false, q + name);
            return result;
        };
        const auto n1 = apply("norm1", input, w);
        const auto proj = apply("qkv", n1, 3 * w);
        const auto pooled = apply("pooled", proj, w);
        const auto after_attn = add(input, apply("attention", pooled, w));
        const auto n2 = apply("norm2", after_attn, w);
        const auto expanded = apply("up", n2, m);
        const auto activated = apply("activation", expanded, m);
        return add(after_attn, apply("down", activated, w));
    };
    require(compose(v.hidden[22], v.rotary_cos, v.rotary_sin, false) == v.hidden[23], "vision23 native residual");
    const auto isolated = compose(source, cosine, sine, true);
    test.measure("isolated." + p + "layer.23", isolated, hidden, false, p + "layer.23");
    qwen35_compare(test.ref, p + "layer.23", isolated);
    require(test.names.size() == 22, "vision23 coverage");
    std::printf("VISION23 comparisons=%zu strict_failures=%d calibrated_failures=%d\n", test.names.size(),
                test.failures, test.calibrated_failures);
}
