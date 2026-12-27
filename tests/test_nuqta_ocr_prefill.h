// Prefill-only replay of Nuqta's first two recurrent layers. No trial
// changes the pristine decoder inputs or advances generation.
void trace_prefill(diagnostic & test, const decoder_weights & decoder, const decoder_outputs & control,
                   const floats & hidden, const std::vector<int> & modalities, converted_weight_cache & cache) {
    const auto & zero = decoder.layers.at(0);
    const auto & one = decoder.layers.at(1);
    const int n = int(modalities.size());
    const dims rows{ 1024, n, 1 };
    require(n >= 4 && hidden.size() == size_t(n) * 1024, "prefill size");
    const auto embeds = test.values("prefill.decoder.inputs_embeds", rows);
    const auto attention = test.values("prefill.linear.0.output", rows);
    const auto layer0 = test.values("prefill.decoder.layer.0", rows);
    const auto input1 = test.values("prefill.linear.1.input", rows);
    auto normalize = [&](floats x, ggml_tensor * norm) {
        floats w(1024);
        require(norm && ggml_nelements(norm) == 1024 && tensor_floats(norm, w.data()), "trace norm");
        for (size_t base = 0; base < x.size(); base += 1024) {
            float scale = rms_scale_cpu(x.data() + base, 1024, attention_config{}.eps);
            for (int j = 0; j < 1024; ++j) x[base + j] = (x[base + j] * scale) * (1.f + w[j]);
        }
        return x;
    };
    auto restore = [&](floats x, const floats & original, int kind) {
        for (int i = 0; i < n; ++i)
            if (kind == 2 ? i >= n - 4 : modalities[i] == kind)
                std::copy_n(original.data() + i * 1024, 1024, x.data() + i * 1024);
        return x;
    };
    auto mlp = [&](floats x, const floats & linear) {
        require(x.size() == linear.size(), "residual");
        for (size_t j = 0; j < x.size(); ++j) x[j] += linear[j];
        auto normalized = normalize(x, zero.post_norm);
        std::vector<floats> parts;
        require(zero.gate->ne[1] == 3584 && zero.up->ne[1] == 3584 && zero.down->ne[1] == 1024 &&
                    project_cpu({ zero.gate, zero.up }, normalized.data(), 1024, n, threads, parts, &cache),
                "trace gate and up");
        auto activation = std::move(parts.at(0));
        for (size_t j = 0; j < activation.size(); ++j) {
            const float g = activation[j];
            activation[j] = (g / (1.0f + std::exp(-g))) * parts[1][j];
        }
        parts.clear();
        require(project_cpu({ zero.down }, activation.data(), 3584, n, threads, parts, &cache), "trace down");
        for (size_t j = 0; j < x.size(); ++j) x[j] += parts[0][j];
        return x;
    };
    auto probe = [&](const string & mode, const floats & x) {
        const string prefix = "trace." + mode + ".";
        projected_linear_outputs o;
        require(linear_cpu(one.linear, x.data(), 1, n, threads, nullptr, nullptr, o, &cache), prefix);
        if (mode == "native") {
            const auto & actual = control.cache.layers.at(1);
            require(o.core.state == actual.recurrent && o.core.conv_history == actual.conv, "layer 1 control");
            test.measure(prefix + "qkv", o.qkv, { 6144, n, 1 }, false, "prefill.linear.1.qkv");
            test.measure(prefix + "a", o.a, { 16, n, 1 }, false, "prefill.linear.1.a");
            test.measure(prefix + "b", o.b, { 16, n, 1 }, false, "prefill.linear.1.b");
        }
        test.measure(prefix + "input", x, rows, mode == "input", "prefill.linear.1.input");
        test.measure(prefix + "conv", o.core.conv_history, { 4, 6144, 1 }, false, "prefill.cache.1.conv_states");
        test.measure(prefix + "state", o.core.state, { 128, 128, 16, 1 }, false, "prefill.cache.1.recurrent_states");
    };
    auto feed = [&](const string & mode, const floats & x, bool original_attention) {
        const string prefix = "trace." + mode + ".";
        floats mixed;
        if (original_attention) {
            mixed = attention;
        } else {
            auto input = normalize(x, zero.input_norm);
            projected_linear_outputs o;
            require(linear_cpu(zero.linear, input.data(), 1, n, threads, nullptr, nullptr, o, &cache), prefix);
            if (mode == "native")
                require(o.core.state == control.cache.layers.at(0).recurrent, "layer 0 control");
            mixed = std::move(o.attention);
            test.measure(prefix + "attention", mixed, rows, false, "prefill.linear.0.output");
        }
        auto y = mlp(x, mixed);
        if (mode == "native") require(y == control.hidden.at(0), "layer 0 residual control");
        test.measure(prefix + "layer0", y, rows, false, "prefill.decoder.layer.0");
        probe(mode, normalize(y, one.input_norm));
    };
    feed("native", hidden, false);
    feed("text", restore(hidden, embeds, 0), false);
    feed("image", restore(hidden, embeds, 1), false);
    feed("embeds", embeds, false);
    feed("attention", hidden, true);
    feed("mlp", embeds, true);
    probe("layer0", normalize(layer0, one.input_norm));
    probe("input", input1);
    auto native = normalize(control.hidden.at(0), one.input_norm);
    probe("text1", restore(native, input1, 0));
    probe("image1", restore(native, input1, 1));
    probe("tail1", restore(native, input1, 2));
}
