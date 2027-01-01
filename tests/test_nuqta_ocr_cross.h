// Each trial switches one or more sources at one decision. Only the
// unmodified decoder supplies native history for the next decision.
struct cross_replay : diagnostic {
    decoder_layer_cache previous, original;

    void load(const char * path, const char * history_path, size_t steps) {
        label = "CROSS";
        const string sha = core_sha256::file(history_path);
        require(!sha.empty() && ref.load(path) && ref.meta("general.architecture") == "nuqta_ocr_cross" &&
                    ref.meta("nuqta.history_sha256") == sha && ref.tensor_names().size() == steps * 3,
                "cross reference");
    }

    floats checked(const string & key, const dims & shape) const {
        auto result = values(key, shape);
        require(core_sha256::bytes(result.data(), result.size() * sizeof(float)) == ref.meta("nuqta.sha256." + key),
                key + " digest");
        return result;
    }

    void step(int i, int tokens, const decoder_layer_weights & layer, const decoder_outputs & output,
              const diagnostic & history, converted_weight_cache & cache) {
        const auto prefix = "cross." + std::to_string(i) + ".";
        const dims shape{ 128, 128, 16, 1 };
        const auto input = checked(prefix + "input", { 1024, tokens, 1 });
        auto conv = checked(prefix + "conv", { 4, 6144, 1 });
        auto state = checked(prefix + "state", shape);
        require(state == history.values(nuqta_ocr::history_key(i, 1), shape), "cross history");
        const auto & current = output.cache.layers.at(1);
        // Recreate the decoder's post-RMS input from the preceding residual.
        auto native = output.hidden.at(0);
        floats weights(1024);
        require(native.size() == input.size() && layer.input_norm && ggml_nelements(layer.input_norm) == 1024 &&
                    tensor_floats(layer.input_norm, weights.data()),
                "cross normalization");
        for (size_t base = 0; base < native.size(); base += 1024) {
            float scale = rms_scale_cpu(native.data() + base, 1024, attention_config{}.eps);
            for (int j = 0; j < 1024; ++j) native[base + j] = (native[base + j] * scale) * (1.f + weights[j]);
        }
        measure(prefix + "input", native, { 1024, tokens, 1 });
        measure(prefix + "conv", current.conv, { 4, 6144, 1 });
        for (int mask = 0; mask < 8; ++mask) {
            if (!i && (mask & 3)) continue;
            const auto & x = mask & 4 ? native : input;
            const auto & c = mask & 2 ? previous.conv : original.conv;
            const auto & s = mask & 1 ? previous.recurrent : original.recurrent;
            projected_linear_outputs o;
            require(linear_cpu(layer.linear, x.data(), 1, tokens, threads, i ? c.data() : nullptr,
                               i ? s.data() : nullptr, o, &cache),
                    "cross projection");
            if (mask == (i ? 7 : 4))
                require(o.core.state == current.recurrent && o.core.conv_history == current.conv, "native replay");
            string code;
            for (int bit : { 4, 2, 1 }) code += (mask & bit) ? 'n' : 'o';
            measure(prefix + code, o.core.state, shape, false, prefix + "state");
        }
        previous = current;
        original.conv = std::move(conv);
        original.recurrent = std::move(state);
    }
};
