// Operator replay uses verified original inputs at every boundary. The last
// vision measurement also composes the block from the original embedding.
void operators(diagnostic & test, const core_gguf::tensor_map & tensors, bool vision) {
    require(test.ref.meta("general.architecture") == "nuqta_ocr_operators" && test.ref.tensor_names().size() == 29,
            "operator inventory");
    if (vision) {
        vision_weights weights;
        require(map_small_vision(tensors, weights), "vision mapping");
        auto g = test.values("input.image_grid_thw", { 3, 1 });
        for (auto v : g) require(v >= 1 && v <= 1024 && v == std::floor(v), "operator grid");
        std::vector<int> grid(g.begin(), g.end());
        int n = grid[1] * grid[2];
        require(grid[0] == 1 && n <= 1024, "patch count");
        string p = "prefill.vision.", q = p + "probe.0.";
        auto c = test.values(p + "rotary_cos", { 64, n }), s = test.values(p + "rotary_sin", { 64, n });
        auto add = [](floats a, const floats & b) {
            require(a.size() == b.size(), "residual");
            for (size_t i = 0; i < a.size(); ++i) a[i] += b[i];
            return a;
        };
        auto op = [&](const string & name, const floats & x) {
            floats y;
            require(vision_test_operator_cpu(weights, {}, 0, name.c_str(), x, grid, c, s, threads, y), name);
            return y;
        };
        auto one = [&](const string & name, const floats & x, int width) {
            test.measure(q + name, op(name, x), { width, n });
            return test.values(q + name, { width, n });
        };
        auto embedded = test.values(p + "embedded", { 768, n });
        auto norm = one("norm1", embedded, 768);
        auto qkv = one("qkv", norm, 2304);
        auto pool = one("pooled", qkv, 768);
        auto residual = add(embedded, one("attention", pool, 768));
        auto norm2 = one("norm2", residual, 768);
        auto up = one("up", norm2, 3072);
        auto act = one("activation", up, 3072);
        auto down = one("down", act, 768);
        require(add(residual, down) == test.values(p + "layer.0", { 768, n }), "original residual");
        auto a = add(embedded, op("attention", op("pooled", op("qkv", op("norm1", embedded)))));
        auto b = op("down", op("activation", op("up", op("norm2", a))));
        test.measure(p + "layer.0", add(a, b), { 768, n });
    }
    const auto linear = decoder_for(tensors).layers.at(1).linear;
    for (bool cached : { false, true }) {
        const string phase = cached ? "cached" : "prefill";
        const string p = phase + ".linear.1.", k = phase + ".cache.1.";
        auto shape = test.ref.shape(p + "input");
        require(shape.size() == 3 && shape[1] > 0 && shape[1] <= 4096 && (!cached || shape[1] == 1), "tokens");
        int n = int(shape[1]);
        auto hidden = test.values(p + "input", { 1024, n, 1 });
        floats conv, state;
        if (cached) {
            conv = test.values("prefill.cache.1.conv_states", { 4, 6144, 1 });
            state = test.values("prefill.cache.1.recurrent_states", { 128, 128, 16, 1 });
        }
        projected_linear_outputs o;
        require(linear_cpu(linear, hidden.data(), 1, n, threads, cached ? conv.data() : nullptr,
                           cached ? state.data() : nullptr, o),
                "linear replay");
        test.measure(p + "qkv", o.qkv, { 6144, n, 1 });
        test.measure(p + "z", o.z, { 2048, n, 1 });
        test.measure(p + "a", o.a, { 16, n, 1 });
        test.measure(p + "b", o.b, { 16, n, 1 });
        test.measure(p + "output", o.attention, { 1024, n, 1 });
        test.measure(k + "conv_states", o.core.conv_history, { 4, 6144, 1 });
        test.measure(k + "recurrent_states", o.core.state, { 128, 128, 16, 1 });
    }
    require(test.names.size() == (vision ? 23 : 14), "operator coverage");
    std::printf("OPERATORS comparisons=%zu strict_failures=%d\n", test.names.size(), test.failures);
}
